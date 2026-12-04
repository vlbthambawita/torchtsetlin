"""Graph Tsetlin machine (torchtsetlin_plans/plans/graph-tm.md): data container, evaluation against a naive
reference, the depth-1 reduction to the convolutional coalesced TM, and learning."""

import pytest
import torch

import torchtsetlin as tt
from torchtsetlin.data import GraphBatch, SymbolTable

# ----------------------------------------------------------------------------- helpers


def _random_graphs(n_graphs, F, n_edge_types=2, n_node_types=1, max_nodes=6, gen=None):
    feats, edges, types, ntypes = [], [], [], []
    for _ in range(n_graphs):
        n = int(torch.randint(1, max_nodes + 1, (1,), generator=gen))
        feats.append(torch.rand(n, F, generator=gen) < 0.4)
        E = int(torch.randint(0, 3 * n, (1,), generator=gen))
        edges.append(torch.randint(0, n, (E, 2), generator=gen))
        types.append(torch.randint(0, n_edge_types, (E,), generator=gen))
        ntypes.append(torch.randint(0, n_node_types, (n,), generator=gen))
    return GraphBatch.from_graphs(feats, edges, types, ntypes if n_node_types > 1 else None,
                                  n_edge_types=n_edge_types, n_node_types=n_node_types)


def _sparse_includes(model, p=0.06, gen=None):
    """Random automata with a few included literals, so that clauses sometimes match."""
    N = model.n_states
    inc = torch.rand(model.ta_state.shape, generator=gen) < p
    model.ta_state.copy_(torch.where(inc, N, N - 1).to(model.ta_state.dtype))
    model._refresh_include()


def _naive_node_matches(model, g, empty_value):
    """The GraphTM definition, node by node and edge by edge (paper App. A.3 / reference
    kernels): a list over graphs of (n_i, C) Boolean last-layer matches. An empty component
    matches; with ``empty_value=False`` an entirely empty clause is then masked out."""
    inc = model.included_mask().cpu()
    Fn = int(model.n_features)
    C = inc.shape[0]
    D, M = model.depth, model.message_size
    bounds = model._layer_bounds()
    bits = model.msg_bits.cpu()
    g = g.to("cpu")
    out = []
    start = 0
    for b in range(len(g)):
        n = int(g.n_nodes[b])
        E = int(g.edges_per_graph[b])
        ed, et = g.edges[start:start + E], g.edge_type[start:start + E]
        start += E

        def comp(j, i, vec):
            a, c = bounds[i], bounds[i + 1]
            pos, neg = inc[j, a:c], inc[j, Fn + a:Fn + c]
            return bool((vec[pos]).all()) and not bool(vec[neg].any())

        x0 = g.node_features[b, :n]
        Mm = torch.zeros(n, C, dtype=torch.bool)
        for q in range(n):
            for j in range(C):
                ok = comp(j, 0, x0[q])
                if model.n_node_types > 1 and g.node_type is not None:
                    ok = ok and int(g.node_type[b, q]) == j % model.n_node_types
                Mm[q, j] = ok
        for i in range(1, D):
            inbox = torch.zeros(n, M, dtype=torch.bool)
            for (s, d), t in zip(ed.tolist(), et.tolist()):
                for j in range(C):
                    if Mm[s, j]:
                        inbox[d, (bits[j] + t) % M] = True
            new = torch.zeros_like(Mm)
            for q in range(n):
                for j in range(C):
                    new[q, j] = Mm[q, j] and comp(j, i, inbox[q])
            Mm = new
        if not empty_value:  # an empty clause does not vote, but its messages still flow
            Mm &= inc.any(dim=1).unsqueeze(0)
        out.append(Mm)
    return out


# ----------------------------------------------------------------------------- symbols


def test_symbol_table_encodings_match_the_reference():
    names = [f"s{i}" for i in range(300)]
    dh = SymbolTable(names, dim=128, encoding="double_hashing")
    i = torch.arange(300)
    assert torch.equal(dh.positions, torch.stack([i % 128, 127 - (i % 127)], dim=1))  # prevprime(128)=127
    oh = SymbolTable(["a", "b", "c"], encoding="one_hot")
    assert oh.dim == 3 and torch.equal(oh.vector(["c", "a"]), torch.tensor([True, False, True]))
    rnd = SymbolTable(names, dim=64, bits=3, seed=1)
    assert rnd.positions.shape == (300, 3)
    assert all(len(set(r)) == 3 for r in rnd.positions.tolist())
    assert torch.equal(rnd.positions, SymbolTable(names, dim=64, bits=3, seed=1).positions)
    assert set(rnd.decode(rnd.vector(["s5", "s9"]))) >= {"s5", "s9"}
    with pytest.raises(ValueError):
        SymbolTable(["a", "a"])


# ----------------------------------------------------------------------------- GraphBatch


def test_graph_batch_slicing_keeps_edges_inside_their_graphs():
    gen = torch.Generator().manual_seed(3)
    g = _random_graphs(7, 5, gen=gen)
    idx = torch.tensor([4, 0, 4, 6])  # duplicates are allowed
    sub = g[idx]
    assert len(sub) == 4 and sub.shape[1] == int(g.n_nodes[idx].max())
    start = torch.cumsum(g.edges_per_graph, 0) - g.edges_per_graph
    s0 = 0
    for k, b in enumerate(idx.tolist()):
        e = int(g.edges_per_graph[b])
        assert torch.equal(sub.edges[s0:s0 + e], g.edges[start[b]:start[b] + e])
        assert torch.equal(sub.node_features[k, : g.n_nodes[b]], g.node_features[b, : g.n_nodes[b]])
        s0 += e
    back = GraphBatch.cat([g[:3], g[3:]])
    assert torch.equal(back.node_features, g.node_features) and torch.equal(back.edges, g.edges)
    assert g[-1].n_nodes.item() == g.n_nodes[-1].item()
    with pytest.raises(ValueError):
        GraphBatch(torch.zeros(1, 2, 3), torch.tensor([2]), torch.tensor([[0, 5]]))


def test_from_sequences_builds_left_and_right_edges():
    sym = SymbolTable(["A", "B"], encoding="one_hot")
    g = GraphBatch.from_sequences([["A", "B", "A"]], sym)
    pairs = sorted(zip(map(tuple, g.edges.tolist()), g.edge_type.tolist()))
    assert pairs == [((0, 1), 1), ((1, 0), 0), ((1, 2), 1), ((2, 1), 0)]
    assert g.edge_type_names == ["left", "right"] and g[0].edge_type_names == ["left", "right"]


# ----------------------------------------------------------------------------- evaluation


@pytest.mark.parametrize("encoding,binding", [("random", "dense"), ("random", "scatter"),
                                              ("double_hashing", "dense"), ("double_hashing", "scatter"),
                                              ("one_hot", "dense")])
def test_evaluation_matches_the_naive_definition(device, encoding, binding, monkeypatch):
    gen = torch.Generator().manual_seed(11)
    g = _random_graphs(6, 7, n_edge_types=3, n_node_types=2, gen=gen)
    m = tt.GraphTsetlinMachine(7, 3, 9, T=5, depth=3, message_size=12, message_bits=2,
                               message_encoding=encoding, n_edge_types=3, n_node_types=2)
    _sparse_includes(m, p=0.05, gen=gen)
    m = m.to(device)
    # hashed messages are bound by a matrix product or by a column scatter, chosen per device
    monkeypatch.setattr(type(m), "_dense_binding", lambda self, N, dev: binding == "dense")
    for empty_value in (True, False):
        ref = _naive_node_matches(m, g, empty_value)
        got = m.node_clause_outputs(g.to(device), empty_value=empty_value).cpu()
        for b, r in enumerate(ref):
            assert torch.equal(got[b, : r.shape[0]], r), (encoding, empty_value, b)
            assert not got[b, r.shape[0]:].any()  # padding never matches
        m.eval()
        clause_out = m.evaluate_clauses(g.to(device)).cpu()
        assert torch.equal(clause_out, torch.stack([r.any(0) for r in _naive_node_matches(m, g, False)]))
        m.train()


def test_paper_worked_message_example():
    """Paper App. A.3, Algorithm 2 / Table 15: sequence 'BAAAE', node hypervector size 8 with
    'A' on bits 0 and 1, one clause C^0 = A with message bits I_cl = [4, 5], message size 8,
    left edges of type 0 and right edges of type 1: node X2 receives H^1_2 = [00001110]."""
    feats = torch.zeros(5, 8, dtype=torch.bool)
    feats[1:4, 0:2] = True  # X1..X3 = A
    # e_{n,n+1} = 0 (from X_n to its right neighbour), e_{n,n-1} = 1
    edges = [(n, n + 1) for n in range(4)] + [(n, n - 1) for n in range(1, 5)]
    types = [0] * 4 + [1] * 4
    g = GraphBatch.from_graphs([feats], [edges], [types], n_edge_types=2)
    m = tt.GraphTsetlinMachine(8, 2, 1, T=5, depth=2, message_size=8, message_bits=2, n_edge_types=2)
    m.msg_bits.copy_(torch.tensor([[4, 5]]))
    st = torch.full_like(m.ta_state, m.n_states - 1)
    st[0, 0] = st[0, 1] = m.n_states  # C^0 = A (both feature bits of A)
    m.ta_state.copy_(st)
    m._refresh_include()
    inbox = m.node_messages(g, 1)[0]
    assert inbox[2].int().tolist() == [0, 0, 0, 0, 1, 1, 1, 0]
    # X1: its left neighbour X0 = B sends nothing, its right neighbour X2 = A sends over type 1
    assert inbox[1].int().tolist() == [0, 0, 0, 0, 0, 1, 1, 0]
    assert m.message_collision_rate() == 0.0



def test_empty_clauses_still_send_messages_when_predicting():
    """Clause 0 is empty, clause 1 = 'a message from clause 0 arrived over type 1'. Clause 1
    learned to read "has a neighbour on that side" while clause 0 was empty during learning,
    so it must keep working in eval(); only clause 0's own vote disappears."""
    feats = torch.zeros(3, 2, dtype=torch.bool)
    g = GraphBatch.from_graphs([feats, feats[:1]], [[(0, 1), (1, 2)], []], [[1, 1], []], n_edge_types=2)
    m = tt.GraphTsetlinMachine(2, 2, 2, T=5, depth=2, message_encoding="one_hot", n_edge_types=2)
    st = torch.full_like(m.ta_state, m.n_states - 1)
    bit = 2 + 0 * 2 + 1  # layer-1 inbox starts after the 2 node features; clause 0, type 1
    st[1, bit] = m.n_states
    m.ta_state.copy_(st)
    m._refresh_include()
    m.eval()
    assert m.evaluate_clauses(g).tolist() == [[False, True], [False, False]]
    assert m.clause_expression(1) == "e11:0"
    learning = m.node_clause_outputs(g, empty_value=True).any(dim=1)
    assert learning.tolist() == [[True, True], [True, False]]

def test_padding_and_batching_do_not_change_outputs(device):
    gen = torch.Generator().manual_seed(5)
    g = _random_graphs(8, 6, gen=gen).to(device)
    m = tt.GraphTsetlinMachine(6, 2, 12, T=5, depth=2, message_size=16, n_edge_types=2).to(device)
    _sparse_includes(m, gen=gen)
    m.eval()
    whole = m.evaluate_clauses(g)
    one_by_one = torch.cat([m.evaluate_clauses(g[i]) for i in range(len(g))])
    assert torch.equal(whole, one_by_one)


# ----------------------------------------------------------------------------- depth 1 = CoTM


def _images(n=12, gen=None):
    return torch.rand(n, 1, 8, 8, generator=gen) < 0.3


def test_from_images_matches_the_convolutional_patch_features():
    gen = torch.Generator().manual_seed(2)
    x = _images(gen=gen)
    conv = tt.ConvCoalescedTsetlinMachine(3, 10, T=5, patch_size=3, input_shape=(1, 8, 8))
    lit = conv._encode(x.to(conv._literal_dtype()))
    g = GraphBatch.from_images(x, 3)
    F = conv.n_features
    assert torch.equal(g.node_features, lit[..., :F] > 0.5)


def test_depth_one_is_the_convolutional_coalesced_machine():
    """Same automata, weights and random stream -> identical votes and identical learning."""
    gen = torch.Generator().manual_seed(4)
    x = _images(16, gen=gen)
    y = torch.randint(0, 3, (16,), generator=gen)
    conv = tt.ConvCoalescedTsetlinMachine(3, 20, T=8, s=3.0, patch_size=3, input_shape=(1, 8, 8))
    graph = tt.GraphTsetlinMachine(conv.n_features, 3, 20, T=8, s=3.0, depth=1)
    graph.weights.copy_(conv.weights)
    g = GraphBatch.from_images(x, 3)
    for step in range(6):
        torch.manual_seed(100 + step)
        v1 = conv.update(x, y, sequential=step % 2 == 1)
        torch.manual_seed(100 + step)
        v2 = graph.update(g, y, sequential=step % 2 == 1)
        assert torch.equal(v1, v2)
        assert torch.equal(conv.ta_state, graph.ta_state)
        assert torch.equal(conv.weights, graph.weights)
    assert (conv.ta_state != conv.n_states - 1).sum() > 50  # the machines did learn
    conv.eval()
    graph.eval()
    assert torch.equal(conv(x), graph(g))


# ----------------------------------------------------------------------------- learning


def _aaa_task(n, gen, L=5):
    """Paper Sec. 3.1: five-letter sequences, positive iff they contain 'AAA'."""
    seqs, ys = [], []
    for _ in range(n):
        s = [("ABCDE")[i] for i in torch.randint(0, 5, (L,), generator=gen)]
        if bool(torch.rand(1, generator=gen) < 0.5):
            k = int(torch.randint(0, L - 2, (1,), generator=gen))
            s[k:k + 3] = ["A"] * 3
        seqs.append(s)
        ys.append(int("AAA" in "".join(s)))
    return seqs, torch.tensor(ys)


@pytest.mark.parametrize("encoding,shared", [("one_hot", False), ("random", True)])
def test_learns_three_consecutive_a(device, encoding, shared):
    gen = torch.Generator().manual_seed(1)
    sym = SymbolTable(list("ABCDE"), encoding="one_hot")
    xs, ys = _aaa_task(3000, gen)
    xt, yt = _aaa_task(1000, gen)
    gtr = GraphBatch.from_sequences(xs, sym).to(device)
    gte = GraphBatch.from_sequences(xt, sym).to(device)
    ytr, yte = ys.to(device), yt.to(device)
    m = tt.GraphTsetlinMachine(5, 2, 8, T=40, s=2.0, depth=2, message_encoding=encoding, message_size=64,
                               n_edge_types=2, shared_node_draw=shared,
                               edge_type_names=["left", "right"]).to(device)
    for _ in range(3):
        perm = torch.randperm(len(gtr), device=device)
        for i in range(0, len(gtr), 25):
            m.update(gtr[perm[i:i + 25]], ytr[perm[i:i + 25]])
    m.eval()
    acc = (m.predict(gte) == yte).float().mean().item()
    assert acc > 0.99
    assert any("A" in m.clause_expression(j, symbols=sym) for j in range(8))


def test_depth_one_cannot_see_neighbours():
    """The same task needs messages: a single node cannot tell 'AAA' from 'ABA'."""
    gen = torch.Generator().manual_seed(1)
    sym = SymbolTable(list("ABCDE"), encoding="one_hot")
    xs, ys = _aaa_task(2000, gen)
    g = GraphBatch.from_sequences(xs, sym)
    m = tt.GraphTsetlinMachine(5, 2, 8, T=40, s=2.0, depth=1, n_edge_types=2)
    for _ in range(3):
        for i in range(0, len(g), 25):
            m.update(g[i:i + 25], ys[i:i + 25])
    m.eval()
    assert (m.predict(g) == ys).float().mean().item() < 0.9


def test_sequential_equals_batches_of_one():
    gen = torch.Generator().manual_seed(8)
    g = _random_graphs(6, 5, gen=gen)
    y = torch.randint(0, 2, (6,), generator=gen)
    a = tt.GraphTsetlinMachine(5, 2, 10, T=6, depth=2, message_size=16, n_edge_types=2)
    b = tt.GraphTsetlinMachine(5, 2, 10, T=6, depth=2, message_size=16, n_edge_types=2)
    b.load_state_dict(a.state_dict())
    torch.manual_seed(9)
    a.update(g, y, sequential=True)
    torch.manual_seed(9)
    for i in range(len(g)):
        b.update(g[i], y[i:i + 1])
    assert torch.equal(a.ta_state, b.ta_state) and torch.equal(a.weights, b.weights)


# ----------------------------------------------------------------------------- API


def test_state_dict_round_trip_and_trainer(tmp_path):
    gen = torch.Generator().manual_seed(6)
    sym = SymbolTable(list("ABCDE"), encoding="one_hot")
    xs, ys = _aaa_task(400, gen)
    g = GraphBatch.from_sequences(xs, sym)
    m = tt.GraphTsetlinMachine(None, 2, 8, T=40, s=2.0, depth=2, message_size=32, n_edge_types=2)
    trainer = tt.Trainer(m, batch_size=25, verbose=False)
    trainer.fit((g, ys), epochs=2)
    assert trainer.evaluate((g, ys))["accuracy"] > 0.5
    pred = trainer.predict(g)
    m2 = tt.GraphTsetlinMachine(None, 2, 8, T=40, s=2.0, depth=2, message_size=32, n_edge_types=2)
    torch.save(m.state_dict(), tmp_path / "g.pt")
    m2.load_state_dict(torch.load(tmp_path / "g.pt"))
    m2.eval()
    assert torch.equal(m2.msg_bits, m.msg_bits)
    assert torch.equal(m2.predict(g), pred)
    assert m2.n_node_features == 5


def test_input_checks():
    m = tt.GraphTsetlinMachine(4, 2, 4, T=5, depth=2, n_edge_types=1)
    with pytest.raises(TypeError):
        m.update(torch.zeros(3, 4, dtype=torch.bool), torch.tensor([0, 1, 0]))
    g = GraphBatch.from_graphs([torch.zeros(2, 4, dtype=torch.bool)], [[(0, 1)]], [[1]])
    with pytest.raises(ValueError):
        m.update(g, torch.tensor([0]))
    with pytest.raises(ValueError):
        tt.GraphTsetlinMachine(4, 2, 4, T=5, message_encoding="bloom")


# ----------------------------------------------------------------------------- explain_node


def _aaa_clauses():
    """Clause 0: C^0 = A. Clause 1: C^0 = A and C^1 = left1:0 AND right1:0 ('an A between two
    A's'), with one-hot messages over the sequence edges of ``from_sequences``."""
    sym = SymbolTable(list("ABCDE"), encoding="one_hot")
    m = tt.GraphTsetlinMachine(5, 2, 2, T=5, depth=2, message_encoding="one_hot", n_edge_types=2,
                               edge_type_names=["left", "right"])
    st = torch.full_like(m.ta_state, m.n_states - 1)
    st[0, 0] = st[1, 0] = m.n_states  # A
    st[1, 5 + 0 * 2 + 0] = st[1, 5 + 0 * 2 + 1] = m.n_states  # clause 0 via left and via right
    m.ta_state.copy_(st)
    m._refresh_include()
    return m, sym


def test_explain_node_traces_messages_to_the_senders_symbols():
    m, sym = _aaa_clauses()
    g = GraphBatch.from_sequences([list("BAAAE"), list("BAAB")], sym)
    assert m.clause_expression(1, symbols=sym) == "A AND left1:0 AND right1:0"
    text = m.explain_node(g, 1, graph=0, symbols=sym)
    assert text.splitlines()[0] == "clause 1 holds at node 2 [A] of graph 0"
    # left-going edges come from the right neighbour, right-going ones from the left neighbour
    assert "left1:0 from node 3 [A] over left: clause 0 up to layer 0" in text
    assert "right1:0 from node 1 [A] over right: clause 0 up to layer 0" in text
    assert text.count("layer 0: A") == 3  # the node itself and both senders
    # X1's left neighbour is a B: the clause fails at the message layer
    fail = m.explain_node(g, 1, graph=0, node=1, symbols=sym)
    assert fail.splitlines()[0].startswith("clause 1 does not hold at node 1")
    assert "<- fails here" in fail.splitlines()[-1]
    assert m.explain_node(g, 1, graph=1) == "clause 1 holds at no node of graph 1"
    assert m.rules(symbols=sym, min_abs_weight=0)[1].startswith("IF A AND left1:0 AND right1:0 THEN")
    with pytest.raises(ValueError):
        m.explain_node(g, 1, graph=2)


# ----------------------------------------------------------------------------- noisy XOR


def _xor_graphs(n, gen, noise, sym):
    """[R2] NoisyXORDemo: two nodes joined both ways by one edge type, one symbol each;
    the label is XOR of the two symbols, with ``noise`` of the labels flipped."""
    a = torch.randint(0, 2, (n, 2), generator=gen)
    y = (a[:, 0] != a[:, 1]).long()
    y = torch.where(torch.rand(n, generator=gen) < noise, 1 - y, y)
    feats = [torch.stack([sym.vector(["AB"[int(a[i, 0])]]), sym.vector(["AB"[int(a[i, 1])]])])
             for i in range(n)]
    return GraphBatch.from_graphs(feats, [[(0, 1), (1, 0)]] * n, [[0, 0]] * n, n_edge_types=1), y


@pytest.mark.parametrize("encoding", ["random", "one_hot"])
def test_learns_noisy_xor_across_two_nodes(device, encoding):
    """The reference NoisyXORDemo settings (depth 2, 10 clauses, T=100, HV 32 with 2 bits,
    256-bit messages with 2 bits, budget 4, 1% noise) at a reduced size. The demo's s=1.0
    only learns example by example (forgetting with probability 1, aggregated over a batch,
    wipes the clauses), so the batched test uses s=2."""
    gen = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    sym = SymbolTable(["A", "B"], dim=32, bits=2, seed=0)
    g, y = _xor_graphs(2000, gen, 0.01, sym)
    gt, yt = _xor_graphs(500, gen, 0.0, sym)
    g, y, gt, yt = g.to(device), y.to(device), gt.to(device), yt.to(device)
    m = tt.GraphTsetlinMachine(32, 2, 10, T=100, s=2.0, depth=2, message_size=256, message_bits=2,
                               message_encoding=encoding, max_included_literals=4).to(device)
    for _ in range(3):
        for i in range(0, len(g), 25):
            m.update(g[i:i + 25], y[i:i + 25])
    m.eval()
    assert (m.predict(gt) == yt).float().mean().item() > 0.99


# ----------------------------------------------------------------------------- per-layer s


def test_feedback_blocks_with_one_block_is_apply_feedback():
    gen = torch.Generator().manual_seed(3)
    C, L, N = 6, 10, 8
    state = torch.randint(0, 2 * N, (C, L), generator=gen).to(torch.uint8)
    counts = [torch.randint(0, 4, (C, L), generator=gen).float() for _ in range(3)]
    n_ib = torch.randint(0, 3, (C,), generator=gen).float()
    a, b = state.clone(), state.clone()
    tt.functional.apply_feedback(a, counts[0].clone(), counts[1].clone(), n_ib.clone(), counts[2].clone(),
                                 n_states=N, s=3.0, max_included_literals=3,
                                 generator=torch.Generator().manual_seed(1))
    tt.functional.apply_feedback_blocks(b, counts[0], counts[1], n_ib, counts[2], [(torch.arange(L), 3.0)],
                                        n_states=N, max_included_literals=3,
                                        generator=torch.Generator().manual_seed(1))
    assert torch.equal(a, b)


def test_feedback_blocks_forget_at_their_own_rate():
    """Type Ib only: block 0 (s=2) loses half a step per event, block 1 (s=10) a tenth."""
    C, L, N = 400, 8, 200
    state = torch.full((C, L), 150, dtype=torch.int16)
    zeros = torch.zeros(C, L)
    n_ib = torch.full((C,), 20.0)
    blocks = [(torch.tensor([0, 1, 4, 5]), 2.0), (torch.tensor([2, 3, 6, 7]), 10.0)]
    tt.functional.apply_feedback_blocks(state, zeros, zeros, n_ib, zeros, blocks, n_states=N,
                                        generator=torch.Generator().manual_seed(0))
    drop = 150.0 - state.float()
    assert abs(drop[:, [0, 1, 4, 5]].mean().item() - 10.0) < 0.3
    assert abs(drop[:, [2, 3, 6, 7]].mean().item() - 2.0) < 0.15


def test_per_layer_specificity():
    m = tt.GraphTsetlinMachine(4, 2, 6, T=5, s=(2.0, 7.0), depth=2, message_size=8)
    assert m.layer_s == (2.0, 7.0) and m.s == 2.0
    cols = m._layer_columns()
    assert [c.tolist() for c in cols] == [[0, 1, 2, 3, 12, 13, 14, 15], list(range(4, 12)) + list(range(16, 24))]
    # all equal: the scalar model, bit for bit
    a = tt.GraphTsetlinMachine(4, 2, 6, T=5, s=(3.0, 3.0), depth=2, message_size=8)
    b = tt.GraphTsetlinMachine(4, 2, 6, T=5, s=3.0, depth=2, message_size=8)
    assert a.layer_s is None
    b.load_state_dict(a.state_dict())
    gen = torch.Generator().manual_seed(4)
    g = _random_graphs(10, 4, n_edge_types=1, gen=gen)
    y = torch.randint(0, 2, (10,), generator=gen)
    for model in (a, b):
        torch.manual_seed(5)
        model.update(g, y)
    assert torch.equal(a.ta_state, b.ta_state)
    # a learning update with per-layer s runs on the block commit and keeps the caches fresh
    m.update(g, y)
    assert torch.equal(m.include_count, (m.ta_state >= m.n_states).sum(1).to(m.include_count.dtype))
    with pytest.raises(ValueError):
        tt.GraphTsetlinMachine(4, 2, 6, T=5, s=(2.0, 3.0, 4.0), depth=2)
    with pytest.raises(ValueError):
        tt.GraphTsetlinMachine(4, 2, 6, T=5, s=(2.0, 3.0), depth=2, max_included_literals=3,
                               budget_mode="hard")
    with pytest.raises(ValueError):
        tt.GraphTsetlinMachine(4, 2, 6, T=5, s=(0.5, 3.0), depth=2)


# ----------------------------------------------------------------------------- padded layout


def test_padded_layout_round_trips_and_slices_like_the_flat_one():
    gen = torch.Generator().manual_seed(21)
    g = _random_graphs(7, 5, n_edge_types=2, n_node_types=2, gen=gen)
    p = g.pad(max_nodes=g.shape[1] + 2, max_edges=int(g.edges_per_graph.max()) + 3)
    assert p.is_padded and not g.is_padded
    assert p.shape[1] == g.shape[1] + 2 and p.edge_slots == 7 * (int(g.edges_per_graph.max()) + 3)
    for a, b in [(p.edges, g.edges), (p.edge_type, g.edge_type), (p.edges_per_graph, g.edges_per_graph)]:
        assert torch.equal(a, b)
    back = p.unpad()
    assert torch.equal(back.node_features, g.node_features) and torch.equal(back.edges, g.edges)
    assert torch.equal(back.node_type, g.node_type)
    for idx in [3, slice(1, 5), torch.tensor([6, 0, 0]), torch.tensor([True, False] * 3 + [True])]:
        a, b = p[idx], g[idx]
        assert a.is_padded and a.shape[1] == p.shape[1]
        assert torch.equal(a.edges, b.edges) and torch.equal(a.edge_type, b.edge_type)
        assert torch.equal(a.unpad().node_features, b.node_features)
    c = GraphBatch.cat([p[:3], p[3:].pad(p.shape[1] + 1, p._padded[0].shape[1] + 1)])
    assert c.is_padded and c.shape[1] == p.shape[1] + 1 and torch.equal(c.edges, g.edges)
    d = p.clone()
    d.copy_(p[torch.tensor([1, 0, 2, 3, 4, 5, 6])])
    assert torch.equal(d.edges, g[torch.tensor([1, 0, 2, 3, 4, 5, 6])].edges)
    with pytest.raises(ValueError):
        g.pad(max_nodes=1)
    with pytest.raises(ValueError):
        d.copy_(g)


@pytest.mark.parametrize("encoding", ["random", "one_hot"])
def test_padded_batches_evaluate_and_learn_like_flat_ones(device, encoding):
    gen = torch.Generator().manual_seed(22)
    g = _random_graphs(9, 6, n_edge_types=2, gen=gen)
    y = torch.randint(0, 3, (9,), generator=gen)
    kw = dict(T=8, depth=3, message_size=16, message_encoding=encoding, n_edge_types=2)
    a = tt.GraphTsetlinMachine(6, 3, 12, **kw)
    _sparse_includes(a, p=0.05, gen=gen)
    b = tt.GraphTsetlinMachine(6, 3, 12, **kw)
    b.load_state_dict(a.state_dict())
    a, b = a.to(device), b.to(device)
    gf, gp = g.to(device), g.pad(max_edges=int(g.edges_per_graph.max()) + 4).to(device)
    big = g.pad(max_nodes=g.shape[1] + 3).to(device)
    for empty in (True, False):
        ref = a.node_clause_outputs(gf, empty_value=empty)
        assert torch.equal(a.node_clause_outputs(gp, empty_value=empty), ref)
        assert torch.equal(a.node_clause_outputs(big, empty_value=empty)[:, : ref.shape[1]], ref)
        assert not a.node_clause_outputs(big, empty_value=empty)[:, ref.shape[1]:].any()
    # same node count and random stream: the eager update is bit for bit the same
    for m, x in ((a, gf), (b, gp)):
        torch.manual_seed(23)
        for _ in range(3):
            m.update(x, y.to(device))
    assert torch.equal(a.ta_state, b.ta_state) and torch.equal(a.weights, b.weights)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_padded_slicing_never_synchronises():
    gen = torch.Generator().manual_seed(24)
    g = _random_graphs(12, 4, n_edge_types=2, gen=gen).pad().to("cuda")
    idx = torch.randperm(12, device="cuda")
    torch.cuda.set_sync_debug_mode("error")
    try:
        parts = [g[idx[i:i + 4]] for i in range(0, 12, 4)] + [g[2:7], g[5]]
        parts[0].clone().copy_(parts[1])
        src, dst, et = parts[0].flat_edges()
        parts[0].flat_edge_mask()
    finally:
        torch.cuda.set_sync_debug_mode(0)
    assert all(p.shape[1] == g.shape[1] for p in parts)


# ----------------------------------------------------------------------------- CUDA fast paths
# (torchtsetlin_plans/plans/graph-tm-fast-paths.md: events mode, fused sequential commits, CUDA graphs)

from torchtsetlin import _triton as K  # noqa: E402

CUDA = torch.device("cuda")
needs_triton = pytest.mark.skipif(not (torch.cuda.is_available() and K.available(CUDA)),
                                  reason="needs CUDA and Triton")


def test_dense_node_draw_is_uniform_over_matching_nodes_and_independent():
    m = tt.GraphTsetlinMachine(3, 2, 2, T=5)
    matches = torch.zeros(1, 5, 2, dtype=torch.bool)
    matches[0, [0, 2, 3], 0] = True  # clause 0 matches at nodes 0, 2, 3
    matches[0, 4, 1] = True          # clause 1 only at node 4
    torch.manual_seed(0)
    draws = [m._draw_nodes(matches.expand(4000, 5, 2)) for _ in range(1)][0]
    p_i, p_ii = draws
    freq = torch.bincount(p_i[:, 0].long(), minlength=5).float() / 4000
    assert torch.allclose(freq[[0, 2, 3]], torch.full((3,), 1 / 3), atol=0.03) and freq[[1, 4]].sum() == 0
    assert (p_i[:, 1] == 4).all() and (p_ii[:, 1] == 4).all()
    joint = (p_i[:, 0] == p_ii[:, 0]).float().mean().item()
    assert abs(joint - 1 / 3) < 0.03  # independent draws agree with probability 1/3
    m.shared_node_draw = True
    a, b = m._draw_nodes(matches)
    assert torch.equal(a, b)


def _aaa_padded(n, seed):
    gen = torch.Generator().manual_seed(seed)
    sym = SymbolTable(list("ABCDE"), encoding="one_hot")
    xs, ys = _aaa_task(n, gen)
    return GraphBatch.from_sequences(xs, sym).pad(5, 8), ys


@needs_triton
def test_events_record_the_literal_rows_and_matching_nodes():
    g, y = _aaa_padded(40, 3)
    g, y = g.to(CUDA), y.to(CUDA)
    m = tt.GraphTsetlinMachine(5, 2, 8, T=10, depth=2, message_encoding="one_hot", n_edge_types=2).to(CUDA)
    _sparse_includes(m, p=0.1, gen=torch.Generator().manual_seed(4))
    xb = m._prepare(g)
    acc = m._new_accumulator(events=True)
    m._accumulate_chunk(xb, m._coerce_targets(y, len(xb), xb.device), acc)
    lit, s_i, s_ii, p_i, p_ii = acc.events
    enc = m._encode(xb)
    running, xs = m._evaluate_layers(enc)
    full = torch.cat(xs + [1.0 - x for x in xs], dim=1).view(40, 5, -1)
    assert torch.equal(lit, full)
    matches = running[-1].view(40, 5, -1)
    b, j = torch.nonzero(s_i, as_tuple=True)
    assert matches[b, p_i[b, j].long(), j].all()  # Type Ia goes to a node where the clause holds
    b, j = torch.nonzero(s_ii, as_tuple=True)
    assert matches[b, p_ii[b, j].long(), j].all()
    assert torch.equal(acc.n_ia, s_i.sum(0).to(acc.n_ia.dtype))


@needs_triton
@pytest.mark.parametrize("seq", [False, True])
def test_padded_updates_take_the_fast_paths_and_learn(compiled, seq, monkeypatch):
    calls = {"commit": 0, "single": 0}
    real_commit, real_single = K.fused_commit, tt.functional.commit_single_example

    def commit(*a, **k):
        calls["commit"] += 1
        return real_commit(*a, **k)

    def single(*a, **k):
        calls["single"] += 1
        return real_single(*a, **k)

    monkeypatch.setattr(K, "fused_commit", commit)
    monkeypatch.setattr(tt.functional, "commit_single_example", single)
    g, y = _aaa_padded(3000 if not seq else 1500, 1)
    gt, yt = _aaa_padded(1000, 2)
    g, y, gt, yt = g.to(CUDA), y.to(CUDA), gt.to(CUDA), yt.to(CUDA)
    torch.manual_seed(0)
    m = tt.GraphTsetlinMachine(5, 2, 8, T=40, s=2.0, depth=2, message_encoding="one_hot",
                               n_edge_types=2, feedback_mode="sequential" if seq else "batch").to(CUDA)
    m.cuda_graphs = False  # count the Python-level calls (a replay runs without them)
    for _ in range(3):
        perm = torch.randperm(len(g), device=CUDA)
        for i in range(0, len(g), 25):
            m.update(g[perm[i:i + 25]], y[perm[i:i + 25]])
    assert calls["single" if seq else "commit"] > 0
    m.eval()
    assert (m.predict(gt) == yt).float().mean().item() > 0.99
    m.train()
    # events mode does not need padding (the kernel takes B and P at run time), the fused
    # sequential step does (it is compiled per shape); per-layer s stays on the eager paths
    calls.update(commit=0, single=0)
    m.update(g[:25].unpad(), y[:25])
    assert calls == ({"commit": 0, "single": 0} if seq else {"commit": 1, "single": 0})
    calls.update(commit=0, single=0)
    p = tt.GraphTsetlinMachine(5, 2, 8, T=40, s=(2.0, 3.0), depth=2, message_encoding="one_hot",
                               n_edge_types=2, feedback_mode="sequential" if seq else "batch").to(CUDA)
    p.update(g[:25], y[:25])
    assert calls == {"commit": 0, "single": 0}


@needs_triton
@pytest.mark.parametrize("seq", [False, True])
def test_padded_graph_updates_never_synchronise_with_the_host(compiled, seq):
    g, y = _aaa_padded(200, 5)
    g, y = g.to(CUDA), y.to(CUDA)
    m = tt.GraphTsetlinMachine(5, 2, 8, T=40, s=2.0, depth=3, message_size=32, n_edge_types=2,
                               max_included_literals=6, feedback_mode="sequential" if seq else "batch").to(CUDA)
    m.cuda_graphs = False
    for i in range(0, 150, 25):  # compile / warm up
        m.update(g[i:i + 25], y[i:i + 25])
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        m.update(g[150:175], y[150:175])
    finally:
        torch.cuda.set_sync_debug_mode(0)


@needs_triton
@pytest.mark.parametrize("seq", [False, True])
def test_padded_graph_updates_replay_cuda_graphs_with_fresh_randomness(seq):
    g, y = _aaa_padded(2000, 6)
    gt, yt = _aaa_padded(500, 7)
    g, y, gt, yt = g.to(CUDA), y.to(CUDA), gt.to(CUDA), yt.to(CUDA)
    torch.manual_seed(0)
    m = tt.GraphTsetlinMachine(5, 2, 8, T=40, s=2.0, depth=2, message_encoding="random", message_size=32,
                               n_edge_types=2, feedback_mode="sequential" if seq else "batch").to(CUDA)
    for _ in range(3):
        for i in range(0, 2000, 25):
            m.update(g[i:i + 25], y[i:i + 25])
    graphs = [v for v in m.__dict__["_graphs"].values() if not isinstance(v, str)]
    assert graphs, "no update was replayed from a CUDA graph"
    m.eval()
    assert (m.predict(gt) == yt).float().mean().item() > 0.99
    m.train()
    # replaying the same update from the same state twice must not repeat the random draws
    # (wrong labels, so that the converged model gets feedback to sample)
    state, weights, yy = m.ta_state.clone(), m.weights.clone(), 1 - y[:25]

    def restore():  # automata and clause weights (both learn); caches in place, so the
        m.ta_state.copy_(state)  # CUDA-graph key (buffer addresses) stays the same
        m.weights.copy_(weights)
        m.include.copy_((state >= m.n_states).to(m.include.dtype))
        m.include_count.copy_((state >= m.n_states).sum(1))

    for _ in range(3):  # make sure this shape is captured, then compare two replays
        restore()
        m.update(g[:25], yy)
    key = next(reversed(m.__dict__["_graphs"]))
    assert not isinstance(m.__dict__["_graphs"][key], str), "the update was not replayed"
    restore()
    m.update(g[:25], yy)
    first = m.ta_state.clone()
    restore()
    m.update(g[:25], yy)
    assert next(reversed(m.__dict__["_graphs"])) == key
    assert not torch.equal(first, m.ta_state)
    inc = m.ta_state >= m.n_states
    assert torch.equal(m.include, inc.to(m.include.dtype))
    assert torch.equal(m.include_bits(), K.pack_bits(inc))


# ----------------------------------------------------------------------------- depth 1 on conv_eval


@needs_triton
def test_depth_one_on_the_kernel_learns_like_the_convolutional_machine_on_cuda():
    """Full-node depth-1 graphs take the convolutional kernels (bit-packed evaluation and node
    draw, fused commit, CUDA graphs): with the same random stream the graph machine learns bit
    for bit like ConvCoalescedTsetlinMachine on CUDA, batched and sequential."""
    gen = torch.Generator().manual_seed(4)
    x = _images(64, gen=gen).to(CUDA)
    y = torch.randint(0, 3, (64,), generator=gen).to(CUDA)
    conv = tt.ConvCoalescedTsetlinMachine(3, 20, T=8, s=3.0, patch_size=3, input_shape=(1, 8, 8)).to(CUDA)
    graph = tt.GraphTsetlinMachine(conv.n_features, 3, 20, T=8, s=3.0, depth=1).to(CUDA)
    graph.weights.copy_(conv.weights)
    g = GraphBatch.from_images(x, 3)
    assert g.full_nodes and g[3:9].full_nodes and g.pad()[2:5].full_nodes
    for step in range(8):
        sl = slice(8 * step, 8 * step + 8)
        torch.manual_seed(100 + step)
        v1 = conv.update(x[sl], y[sl])
        torch.manual_seed(100 + step)
        v2 = graph.update(g[sl], y[sl])
        assert torch.equal(v1, v2)
        assert torch.equal(conv.ta_state, graph.ta_state) and torch.equal(conv.weights, graph.weights)
    assert (conv.ta_state != conv.n_states - 1).sum() > 50
    conv.eval()
    graph.eval()
    assert torch.equal(conv(x), graph(g))


@needs_triton
def test_kernel_path_is_exact_and_only_taken_for_full_depth_one_batches(monkeypatch):
    calls = {"n": 0}
    real = K.conv_eval

    def spy(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(K, "conv_eval", spy)
    gen = torch.Generator().manual_seed(9)
    g = GraphBatch.from_images(_images(12, gen=gen), 3).to(CUDA)
    m = tt.GraphTsetlinMachine(g.n_features, 3, 30, T=8, depth=1)
    _sparse_includes(m, p=0.05, gen=gen)
    m = m.to(CUDA).eval()
    out = m.evaluate_clauses(g)
    assert calls["n"] > 0
    enc = m._encode(m._prepare(g))
    enc.full = False
    dense, _ = m._evaluate(enc, empty_value=False)
    assert torch.equal(out, dense)
    # not full (different node counts), depth 2, or typed nodes: the dense path
    calls["n"] = 0
    r = _random_graphs(6, 5, gen=gen).to(CUDA)
    assert not r.full_nodes
    tt.GraphTsetlinMachine(5, 2, 10, T=6, n_edge_types=2).to(CUDA).eval().evaluate_clauses(r)
    tt.GraphTsetlinMachine(g.n_features, 3, 10, T=6, depth=2, message_size=8).to(CUDA).eval().evaluate_clauses(g)
    assert calls["n"] == 0


@needs_triton
def test_replays_keep_full_and_padded_batches_apart():
    """Issue #35: a capture made for a full batch (bit-packed path, no node mask) replayed
    for a padded batch of the same shape, so padding nodes matched clauses."""
    full = GraphBatch.from_graphs([torch.ones(2, 1), torch.ones(2, 1)]).pad().to(CUDA)
    part = GraphBatch.from_graphs([torch.ones(1, 1), torch.ones(1, 1)]).pad(max_nodes=2, max_edges=0).to(CUDA)
    assert full.full_nodes and not part.full_nodes and full.shape == part.shape
    m = tt.GraphTsetlinMachine(1, 2, 2, T=10, depth=1).to(CUDA)
    m.ta_state.zero_()
    m.ta_state[:, 1] = 255  # every clause requires NOT x0: only padding could match
    m.weights.fill_(1)  # no cancelling votes
    m._refresh_include()
    y = torch.zeros(2, dtype=torch.long, device=CUDA)
    for _ in range(5):
        m.update(full, y)  # warm up, capture, replay
    assert m.update(part, y).abs().sum().item() == 0


@needs_triton
@pytest.mark.parametrize("first_full", [True, False])
def test_alternating_full_and_padded_batches_replay_the_right_path(first_full):
    gen = torch.Generator().manual_seed(35)
    P, F = 3, 6

    def batch(sizes):
        return GraphBatch.from_graphs([torch.rand(n, F, generator=gen) > 0.5 for n in sizes]).pad(
            max_nodes=P, max_edges=0).to(CUDA)

    torch.manual_seed(0)
    m = tt.GraphTsetlinMachine(F, 2, 10, T=8, s=3.0, depth=1).to(CUDA)
    y = torch.randint(0, 2, (4,), device=CUDA)
    order = [True, False] if first_full else [False, True]
    for step in range(10):  # every key is captured on its third use and replayed after
        for is_full in order:
            x = batch([P] * 4 if is_full else [1, 2, P, 1])
            assert x.full_nodes == is_full
            expected = m(x).clamp(-m.T, m.T)  # eager, training semantics; update clamps
            assert torch.equal(m.update(x, y), expected), (step, is_full)
    assert {key[-1] for key in m.__dict__["_graphs"]} == {True, False}  # a capture per path
