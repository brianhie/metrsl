"""Figure 3. MetRS-L is a distinct, conserved class I aaRS lineage.
One function per panel; every number shown is computed here from the source tables."""
import os, re, glob, json, collections
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Wedge
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from Bio import Phylo
from Bio.PDB import MMCIFParser
from Bio.PDB.Polypeptide import three_to_index, index_to_one
import logomaker
from figstyle import *
import data as D
import treeplot as TP

S = "src/fig3.py"
MV = METRSL["present"]
ST = f"{CACHE}/struct"
I = f"{GEN}/interact"
OM = f"{DATA}/omics_results"
SEQ = LinearSegmentedColormap.from_list("seqblue", ["white"] + SEQ_BLUE)


def LAYOUT():
    """Fig 3 = phylogeny and biochemistry. A (tree) | B (domains, the one domain key) over C (D1 model on 1F4L,
    sharing B's key); D (pocket table + logos) | E (signatures). Old 3C (detailed) -> Extended Data phylogeny/structure D, old 3G (RER)
    -> its C; old 3F, 3H, 3I -> Fig 2G, 2F, 2H (spec) and Extended Data MetRS-L F, G (antiterminator, Lys test);
    since 2026-12-18 (new Fig 2F) those are Fig 2H, 2G, 2I.
    2026-12-18: new row under A-C with D = pocket zoom (E. coli MetRS crystal | MetRS-L
    model, one camera) and E = signatures (same place as before); the pocket table + logos move from D to F (bottom row).
    2026-12-21 (letter page, 171.9 mm at true size, packed, horizontal): three rows of two, A | B, C | D, E | F (letters unchanged);
    the pocket renders keep their 52 mm width (registered in numbers_fig3 'render')."""
    # D (pocket zoom) | E (pocket table + one logo over all MetRS-L representatives). The full domain set, the signature logos (old E)
    # and the two route-status pocket logos -> the supplementary phylogeny/structure figure. Packing: the tree key
    # right under the tree (box 84 mm tall), C's pLDDT/RMSD on its header line so the structure fills the box
    # Reorganized: a two-row grid. Row 1: A (tree) | B (all domain
    # architectures) over C (structure, pLDDT/RMSD on its header line), the right column ending with the tree box. Row 2: D (the two
    # pocket renders) | E (pocket table over one logo), tops aligned
    H = 165
    L = {
        "a": (0, 3.5, 86, 100),
        "b": (124.5, 10.5, 46.5, 36),
        "c": (89, 58, 82.9, 45.5),
        "d": [(1, 111, 46, 49), (50, 111, 46, 49)],
        "e": [(125, 113, 38, 30), (111, 149.5, 46, 8.5)],          # logo centred under the table and its row labels
    }
    letters = {"a": (0, 0), "b": (88, 0), "c": (88, 54), "d": (0, 107), "e": (99, 107)}
    funcs = {"a": lambda ax, R: panel_a(ax, R, geom=(30, 40, 49, 40), sb_at="key"),   # larger tree, scale bar in the key
             "b": panel_b,                          # all fourteen proteins
             "c": lambda ax, R: panel_c_overlay(ax, R, key=False, metrics_header=True),
             "d": panel_pocket, "e": lambda axes, R: panel_d(axes, Remap(R, {"d": "e"}), logos="combined")}
    return H, L, letters, funcs


def _fasta(fn):
    out, n, b = {}, None, []
    for line in open(fn):
        if line.startswith(">"):
            if n:
                out[n] = "".join(b)
            n, b = line[1:].split()[0], []
        else:
            b.append(line.strip())
    if n:
        out[n] = "".join(b)
    return out


def _crop(img, pad=10):
    """Crop transparent margins of an RGBA render."""
    if img.shape[2] < 4:
        return img
    m = img[:, :, 3] > 0.01
    ys, xs = np.where(m)
    return img[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]


# ============================================================================ a. MetRS-family placement tree (rooted, circular; 2026-12-08)
# "no need to redo unrooted, rooted is ok": 3A is a rooted tree; the unrooted candidate is gone. figstyle.NONP_3A picks it:
#   False (until the go): the T1_all_C60_rooted, with the five NP ligases, as drawn since 2026-12-08; no ED5.
#   True: the no-NP control T1_noNP_C60_rooted (the T1_all alignment without the NP ligases, same columns;
#         placement_noNP, the formats). The NP tree, drawn as before, becomes Extended Data Fig. 5A (the family test).
# Run lists come from the run tables only (the robustness_table.tsv; with NONP_3A also the robustness_noNP.tsv). No runs/
# directory is globbed, so a tree file that appears there (the T1_none.C60, say) changes nothing.
FIG3A_TREES = {   # dir and run table (D.PATHS keys), tree file, key_nodes.tsv tree key, run name; np = has the NP ligases
    "all_C60": dict(fig="placement_fig", runs="placement_runs", file="T1_all_C60_rooted.nwk", key="T1_all_C60_rooted", run="T1_all.C60",
                    np=True, by="main"),
    "noNP_C60": dict(fig="placement_noNP_fig", runs="placement_noNP_runs", file="T1_noNP_C60_rooted.nwk", key="T1_noNP_C60_rooted",
                     run="T1_noNP.C60", np=False, by="no-NP control"),
}
FIG3A_TREE = "noNP_C60" if NONP_3A else "all_C60"     # Fig 3A
ED5A_TREE = "all_C60"                                  # Extended Data Fig. 5A (drawn only with NONP_3A)
RUN_TABLES = (("main", "placement_runs", "placement_run_trees"),                       # (name, run table, directory of <run>.treefile)
              ("no-NP control", "placement_noNP_runs", "placement_noNP_run_trees"))    # read only with NONP_3A
M2K = {True: "MetRS2+MetRS-L+NP", False: "MetRS2+MetRS-L"}     # the clade MetRS2 + MetRS-L (+ the NP ligases where the tree has them)
KEY_CLADES = {                  # key_nodes.tsv clade label (longest matching prefix) -> our name
    "MetRS-L clade": "MetRS-L", "MetRS-L + immediate sister": "MetRS-L+sister", "MetRS2 + MetRS-L + NP ligases": "MetRS2+MetRS-L+NP",
    "MetRS2 + MetRS-L": "MetRS2+MetRS-L", "MetRS1": "MetRS1", "MetRS2 alone": "MetRS2 alone", "KASSS-type MetRS-L": "KASSS",
    "KMSKS-type MetRS-L": "KMSKS"}
IVL = ("IleRS", "ValRS", "LeuRS")          # the root: the IleRS/ValRS/LeuRS outgroup leaves (as in rooted())
PAIR_GENOMES = ("Eisenbacteria CAIMUX01", "Fermentibacterota JAFGKV01")    # the MAG MetRS2 pair of the checks (2026-12-09):
                                                                           # MetRS-L's sister in 10 runs, inside MetRS2 in the Fig 3A tree
SUPERSEDED_RUNS = {"T1_noNP.C60": "placement_noNP_superseded"}   # run -> D.PATHS key of the directory holding its superseded run (same
# <run>.* names): the first no-NP C60 run (default -nm 1000, UFBoot not converged). It was rerun with -nm 5000 (converged)
# and runs/ links to the rerun. Read with NONP_3A only (ED5B).


def _run_tables_where():
    """The run tables read (fig3a_runs), '; '-joined: the claim source of a check (R.src takes the list, one row per file)."""
    return "; ".join(D.PATHS[k] for _, k, _ in RUN_TABLES[:2 if NONP_3A else 1])


def _fig3a_tables(spec):
    pf = D.PATHS[spec["fig"]]
    tips = pd.read_csv(f"{pf}/tips.tsv", sep="\t", dtype={"metrsl_subtype": str, "route_status": str}).set_index("leaf")
    kn = pd.read_csv(f"{pf}/key_nodes.tsv", sep="\t", dtype=str)
    runs = pd.read_csv(D.PATHS[spec["runs"]], sep="\t", dtype=str).set_index("run")
    return tips, kn, runs


def fig3a_runs():
    """Every placement run: the robustness_table.tsv and, with NONP_3A, the robustness_noNP.tsv (the no-NP runs and
    the T1_none.C60, its 25th run). Adds 'table' (source) and 'trees' (directory of <run>.treefile); a run in both tables raises."""
    out = []
    for nm, k, kt in RUN_TABLES[:2 if NONP_3A else 1]:
        r = pd.read_csv(D.PATHS[k], sep="\t", dtype=str)
        if r.empty:
            raise ValueError(f"{D.PATHS[k]}: no runs")
        out.append(r.assign(table=nm, trees=D.PATHS[kt]))
    r = pd.concat(out, ignore_index=True)
    if r.run.duplicated().any():
        raise ValueError(f"placement runs in more than one table: {sorted(set(r.run[r.run.duplicated()]))}")
    return r.set_index("run")


def _leafsets(t):
    """id(node) -> frozenset of the leaf names below it (one postorder pass)."""
    ls = {}
    for c in t.find_clades(order="postorder"):
        ls[id(c)] = frozenset([c.name]) if c.is_terminal() else frozenset().union(*(ls[id(ch)] for ch in c.clades))
    return ls


def _clade_node(t, members, ls=None):
    """First node (preorder) of the rooted tree t whose leaf set is `members`; None if `members` is not a clade."""
    m = frozenset(members)
    ls = _leafsets(t) if ls is None else ls
    return next((c for c in t.find_clades() if ls[id(c)] == m), None)


def _sister_kind(desc, sis, tp, n_group):
    """Parses the immediate-sister description of the describe_sister() (also the copy) and checks it against the sister
    leaves. Returns dict(kind, ok, ...): kind None (ok None) if the description has no known form; the leaf count and support are
    checked against key_nodes.tsv either way."""
    st = tp.loc[sis]
    groups = {k: int(v) for k, v in st.group.value_counts().items()}
    dom = st.domain.fillna("reference")
    cyto = sorted(n for n in sis if n.startswith("REFCYTO|"))
    n_ar, n_ba = int((dom == "d__Archaea").sum()), int((dom == "d__Bacteria").sum())
    m = re.fullmatch(r"archaeo-eukaryotic MetRS2 group \((\d+): (\d+) archaeal \+ (\d+) bacterial MetRS2, human/yeast cytoplasmic MetRS\)", desc)
    if m:
        ok = ((len(sis), n_ar, n_ba) == tuple(int(v) for v in m.groups()) and groups == {"MetRS2": len(sis)}
              and [x.split("|")[1].split("_")[0] for x in cyto] == ["Human", "Yeast"] and len(sis) == n_ar + n_ba + len(cyto))
        return dict(kind="archaeo-eukaryotic", ok=ok, n=len(sis), n_archaea=n_ar, n_bacteria=n_ba, cytoplasmic=cyto)
    m = re.fullmatch(r"MetRS2 of (.+) \((MAGs?)\)", desc)
    if m:                          # 'MetRS2 of Eisenbacteria CAIMUX01 + Fermentibacterota JAFGKV01 (MAGs)': <phylum> <genus code> per leaf
        parts = m.group(1).split(" + ")
        got = sorted(" ".join(n.split("|")[1:3]) for n in sis)
        ok = (sorted(parts) == got and groups == {"MetRS2": len(sis)} and all(str(tp.isolate[n]) == "False" for n in sis)
              and (m.group(2) == "MAGs") == (len(sis) > 1))
        return dict(kind="MAGs", ok=ok, n=len(sis), genomes=parts)
    m = re.fullmatch(r"NP ligases \((\d+)\)", desc)
    if m:
        return dict(kind="NP", ok=groups == {"NP": int(m.group(1))}, n=len(sis))
    m = re.fullmatch(r"all MetRS2 \((\d+)\)", desc)
    if m:
        return dict(kind="all MetRS2", ok=groups == {"MetRS2": int(m.group(1))} == {"MetRS2": n_group.get("MetRS2", 0)}, n=len(sis))
    m = re.fullmatch(r"all MetRS2 \+ NP ligases \((\d+) \+ (\d+)\)", desc)
    if m:
        want = {"MetRS2": int(m.group(1)), "NP": int(m.group(2))}
        return dict(kind="all MetRS2 + NP", ok=groups == want == {k: n_group.get(k, 0) for k in want}, n=len(sis))
    try:
        js = json.loads(desc)
    except ValueError:
        js = None
    if isinstance(js, dict):
        return dict(kind="groups", ok=js == groups, n=len(sis), groups=groups)
    return dict(kind=None, ok=None, n=len(sis))


def fig3a_tree(name):
    """Reads one rooted placement tree and returns its tips, groups, key nodes (by tip set) and supports, after checking them against
    its key_nodes.tsv (support strings, leaf counts, monophyly), its run table and its root (the split between the IleRS/ValRS/LeuRS
    leaves and the rest); raises on any disagreement."""
    spec = FIG3A_TREES[name]
    tips, kn, runs = _fig3a_tables(spec)
    fn = f"{D.PATHS[spec['fig']]}/{spec['file']}"
    t = Phylo.read(fn, "newick")
    leaves = [x.name for x in t.get_terminals()]
    if set(leaves) - set(tips.index):
        raise ValueError(f"{spec['file']}: leaves missing from tips.tsv: {sorted(set(leaves) - set(tips.index))[:3]}")
    tp = tips.loc[leaves]
    grp = tp.group
    if bool((grp == "NP").any()) != spec["np"]:
        raise ValueError(f"{spec['file']}: NP ligase leaves {'present' if (grp == 'NP').any() else 'absent'}, but FIG3A_TREES has np={spec['np']}")
    m2k = M2K[spec["np"]]
    sets = {"MetRS-L": set(grp.index[grp == "MetRS-L"]), "MetRS1": set(grp.index[grp == "MetRS1"]),
            m2k: set(grp.index[grp.isin(["MetRS2", "MetRS-L", "NP"])]), "MetRS2 alone": set(grp.index[grp == "MetRS2"]),
            "KASSS": set(tp.index[(grp == "MetRS-L") & (tp.metrsl_subtype == "KASSS")]),
            "KMSKS": set(tp.index[(grp == "MetRS-L") & (tp.metrsl_subtype == "KMSKS")])}
    nodes, sup = {}, {}
    ls = _leafsets(t)
    for k, s in sets.items():
        nodes[k] = _clade_node(t, s, ls)
        sup[k] = nodes[k].name if nodes[k] is not None else None
    if nodes["MetRS-L"] is None:
        raise ValueError(f"{spec['file']}: MetRS-L is not monophyletic")
    par = t.get_path(nodes["MetRS-L"])
    par = par[-2] if len(par) >= 2 else t.root
    sis = [x.name for x in par.get_terminals() if x.name not in sets["MetRS-L"]]
    nodes["MetRS-L+sister"], sup["MetRS-L+sister"] = par, par.name
    st = tp.loc[sis]
    comp = dict(n=len(sis), groups={k: int(v) for k, v in st.group.value_counts().items()},
                domains={k: int(v) for k, v in st.domain.fillna("reference").value_counts().items()},
                references=[st.display_label[n] for n in sis if str(st.leaf_class[n]).startswith("reference")])
    # agreement with key_nodes.tsv (support strings exactly as printed, leaf counts, monophyly)
    rows = kn[kn.tree == spec["key"]]
    if rows.empty:
        raise ValueError(f"key_nodes.tsv has no rows for {spec['key']}")
    bad, kv = [], {}
    for r in rows.itertuples():
        p_ = max((p_ for p_ in KEY_CLADES if r.clade.startswith(p_)), key=len, default=None)
        if p_ is None:
            bad.append(f"unknown key_nodes clade {r.clade!r}"); continue
        k = KEY_CLADES[p_]
        if k not in nodes:
            bad.append(f"key_nodes clade {r.clade!r} ({k}) does not belong to a tree {'with' if spec['np'] else 'without'} NP ligases"); continue
        mono = r.monophyletic == "True"
        kv[k] = dict(label=r.clade, monophyletic=mono, support=r.support_UFBoot_SHaLRT if mono else None, n=int(r.n_leaves) if mono else None)
        if mono != (nodes[k] is not None):
            bad.append(f"{k}: monophyletic {nodes[k] is not None} here vs {mono} in key_nodes.tsv")
        elif mono:
            n_ = len(par.get_terminals()) if k == "MetRS-L+sister" else len(sets[k])
            if sup[k] != r.support_UFBoot_SHaLRT or n_ != int(r.n_leaves):
                bad.append(f"{k}: {sup[k]} ({n_} leaves) here vs {r.support_UFBoot_SHaLRT} ({r.n_leaves}) in key_nodes.tsv")
    miss = [k for k in ("MetRS-L", "MetRS-L+sister", m2k, "MetRS1", "KASSS", "KMSKS") if k not in kv]
    bad += [f"key_nodes.tsv lacks {k} for {spec['key']}" for k in miss]
    bad += [f"{k} is not a clade, but Fig 3A marks it as a key node" for k in (m2k, "MetRS1") if nodes[k] is None]
    # agreement with the run table (UF/SH order there as in key_nodes)
    rr = runs.loc[spec["run"]]
    m2col = "MetRS2_MetRSL_NP_clade_UF_SH" if spec["np"] else "MetRS2_MetRSL_clade_UF_SH"
    for col, k in (("MetRSL_monophyly_UF_SH", "MetRS-L"), ("MetRSL_plus_sister_UF_SH", "MetRS-L+sister"), (m2col, m2k),
                   ("MetRS1_clade_UF_SH", "MetRS1")):
        want = sup[k] if nodes[k] is not None else "not a clade"
        if rr[col] != want:
            bad.append(f"run table {spec['run']} {col} {rr[col]} vs {want}")
    if not spec["np"] and rr["MetRS2_MetRSL_NP_clade_UF_SH"] != "n/a (no NP ligases)":
        bad.append(f"run table {spec['run']} MetRS2_MetRSL_NP_clade_UF_SH {rr['MetRS2_MetRSL_NP_clade_UF_SH']!r} in a run without NP ligases")
    if int(rr.n_taxa) != len(leaves):
        bad.append(f"run table {spec['run']} n_taxa {rr.n_taxa} vs {len(leaves)} leaves")
    if kv.get("MetRS-L+sister") and not kv["MetRS-L+sister"]["label"].endswith(rr.immediate_sister):
        bad.append(f"immediate sister: key_nodes {kv['MetRS-L+sister']['label']!r} vs run table {rr.immediate_sister!r}")
    if bad:
        raise ValueError(f"Fig 3A {name}: " + "; ".join(bad))
    # the root: the split between the IleRS/ValRS/LeuRS leaves and the rest; the run's root note must agree with it
    otype = lambda n: re.match(r"^OUT_([A-Za-z]+RS)\|", n).group(1)
    og = [n for n in leaves if grp[n] == "outgroup"]
    rc = [frozenset(x.name for x in c.get_terminals()) for c in t.root.clades]
    side = min(rc, key=len)
    ivl = frozenset(n for n in og if otype(n) in IVL)
    rtypes = [x for x in IVL if any(otype(n) == x for n in side)]
    note = "" if pd.isna(rr.root_note) else str(rr.root_note)
    m_ = re.fullmatch(r"outgroups not a clade; rooted on the (\d+) ([A-Za-z/]+) leaves", note)
    if note == "":                 # all outgroups were one clade in the run's own rooting: then the ingroup is a clade here
        note_ok = _clade_node(t, set(leaves) - set(og), ls) is not None
    else:
        note_ok = bool(m_) and int(m_.group(1)) == len(side) and m_.group(2).split("/") == rtypes
    if len(rc) != 2 or not ivl or side != ivl or not note_ok:
        raise ValueError(f"Fig 3A {name}: root split {sorted(side)} vs the {len(ivl)} IleRS/ValRS/LeuRS leaves; run root note {note!r}")
    root = dict(children=[len(c) for c in rc], outgroup_side=sorted(tp.display_label[n] for n in side))
    rest = [n for n in og if n not in side]
    oc = None
    if rest:                                          # the other outgroup leaves (CysRS): their clade and what it groups with
        ca = t.common_ancestor(rest)
        mono_ = len(ca.get_terminals()) == len(rest)
        pa = t.get_path(ca)
        pa = pa[-2] if mono_ and len(pa) >= 2 else (t.root if mono_ else ca)
        sib = [x.name for x in pa.get_terminals() if x.name not in rest]
        wg = {k: int(v) for k, v in tp.loc[sib].group.value_counts().items()}
        oc = dict(monophyletic=mono_, support=ca.name if mono_ else None, with_groups=wg, with_support=pa.name,
                  sister_to_ingroup=mono_ and wg == {k: int(v) for k, v in grp[grp != "outgroup"].value_counts().items()})
    outg = dict(n=len(og), types=rtypes + sorted({otype(n) for n in rest} - set(rtypes)), leaf_class=sorted(set(tp.loc[og].leaf_class)),
                root_types=rtypes, n_root=len(side), others=dict(types=sorted({otype(n) for n in rest}), n=len(rest), placement=oc))
    ec = [n for n in leaves if n.startswith("REFM2|Ecoli|")]
    ecoli = dict(leaf=ec[0], group=grp[ec[0]], label=tp.display_label[ec[0]]) if len(ec) == 1 else None
    rs = tp[grp == "MetRS-L"].route_status.fillna("")
    desc = kv["MetRS-L+sister"]["label"].split(": ", 1)[1]
    counts = {k: int(v) for k, v in grp.value_counts().items()}
    sk = _sister_kind(desc, sis, tp, counts)
    same = nodes["MetRS-L+sister"] is nodes[m2k]      # MetRS-L's sister is all of MetRS2 (+ the NP ligases): one node
    if same != (sk["kind"] in ("all MetRS2", "all MetRS2 + NP")):
        raise ValueError(f"Fig 3A {name}: sister {desc!r} vs MetRS-L + sister {'=' if same else '!='} the {m2k} node")
    sd = None
    if sk["kind"] == "MAGs":                          # MetRS2 of MAGs: what they are (tips.tsv), against the tree's genome MetRS2
        ln = pd.to_numeric(tp.length, errors="coerce")
        m2l = ln[(grp == "MetRS2") & ln.notna()]
        if ln[sis].isna().any():
            raise ValueError(f"Fig 3A {name}: no length in tips.tsv for a sister leaf")
        sd = dict(genome={n: " ".join(n.split("|")[1:3]) for n in sis}, length={n: int(ln[n]) for n in sis},
                  route_status={n: str(tp.route_status[n]) for n in sis}, routes={n: str(tp.routes[n]) for n in sis},
                  hq={n: str(tp.hq[n]) == "True" for n in sis}, isolate={n: str(tp.isolate[n]) == "True" for n in sis},
                  metrs2_length_median=float(m2l.median()), n_metrs2_with_length=int(len(m2l)),
                  n_metrs2_le_longest=int((m2l <= max(ln[n] for n in sis)).sum()))
    return dict(name=name, file=fn, spec=spec, tree=t, tips=tp, sets=sets, nodes=nodes, support=sup, sister=comp, key_nodes=kv, run=rr,
                sister_desc=desc, sister_short=re.sub(r"\s*\(.*\)$", "", desc), sister_ok=sk["ok"], sister_kind=sk, sister_is_m2=same,
                sister_detail=sd, m2key=m2k, root_note=note, root=root, outgroups=outg, ecoli=ecoli,
                route_status={k: int(v) for k, v in rs.value_counts().items()}, counts=counts)


def fig3a_sister_runs(a):
    """MetRS-L's immediate sister across the runs (fig3a_runs()) on the drawn tree's alignment: by model within its taxon set, and by
    taxon set within each model. The legend says 'changes between models and taxon sets' only if both vary."""
    runs = fig3a_runs()
    r0 = a["run"]
    al = runs[runs.alignment == r0.alignment]
    by_model = {r.model: r.immediate_sister for r in al[al.taxon_set == r0.taxon_set].itertuples()}
    by_taxa = {m: {r.taxon_set: r.immediate_sister for r in x.itertuples()} for m, x in al.groupby("model")}
    return dict(alignment=r0.alignment, n_runs=len(al), n_distinct=int(al.immediate_sister.nunique()),
                same_taxon_set=dict(taxon_set=r0.taxon_set, by_model=by_model, n_distinct=len(set(by_model.values()))),
                by_taxon_set={m: dict(n_taxon_sets=len(v), n_distinct=len(set(v.values()))) for m, v in by_taxa.items()},
                varies_with_model=len(set(by_model.values())) > 1, varies_with_taxon_set=any(len(set(v.values())) > 1 for v in by_taxa.values()))


def iqtree_log(trees, run):
    """IQ-TREE's log of a run: <trees>/<run>.log, else the log beside the real <run>.treefile (a symlinked run, e.g. the T1_none.C60
    in the runs/). The last analysis in the file (a resumed run writes its header again) must have finished. Returns its
    UFBoot status (converged = no 'bootstrap analysis did not converge' warning), tree-search iterations and the -B / -nm options."""
    fn = f"{trees}/{run}.log"
    if not os.path.exists(fn):
        fn = os.path.join(os.path.dirname(os.path.realpath(f"{trees}/{run}.treefile")), f"{run}.log")
    if not os.path.exists(fn):
        raise FileNotFoundError(f"IQ-TREE log of {run}: not in {trees} nor beside its tree file")
    txt = open(fn).read()
    i = txt.rfind("\nIQ-TREE version")
    seg = txt[i + 1:] if i >= 0 else txt
    m = re.search(r"TREE SEARCH COMPLETED AFTER (\d+) ITERATIONS", seg)
    cmd = re.search(r"^Command: (.*)$", seg, re.M)
    if not seg.startswith("IQ-TREE version") or m is None or cmd is None:
        raise ValueError(f"{fn}: the last IQ-TREE analysis in the log has no header, command or finished tree search")
    B = re.search(r"(?:^|\s)-(?:B|bb) (\d+)", cmd.group(1))
    nm = re.search(r"(?:^|\s)-nm (\d+)", cmd.group(1))
    return dict(log=os.path.realpath(fn), converged="WARNING: bootstrap analysis did not converge" not in seg, iterations=int(m.group(1)),
                ufboot_replicates=int(B.group(1)) if B else None, nm=int(nm.group(1)) if nm else None, analyses_in_log=txt.count("IQ-TREE version"),
                command=cmd.group(1).strip())


def _iqtree_logL(fn):
    """'Log-likelihood of the tree' of an IQ-TREE .iqtree report."""
    m = re.search(r"^Log-likelihood of the tree: (-?\d+\.\d+)", open(fn).read(), re.M)
    if m is None:
        raise ValueError(f"{fn}: no 'Log-likelihood of the tree'")
    return float(m.group(1))


def _run_sister(fn, tips):
    """MetRS-L's immediate sister in a run's tree file (IQ-TREE, unrooted, labels SH-aLRT/UFBoot) rooted on its first IleRS/ValRS/LeuRS
    leaf: the smallest clade strictly containing MetRS-L (supports by split, so no label moves on rerooting). Returns the sister leaves,
    their groups and genomes, the clade's UFBoot/SH-aLRT and MetRS-L's position: nested within MetRS2 (the sister is part of it), sister
    to MetRS2 (all of it, + the NP ligases where present) or other."""
    allc, _, lab = _run_splits(fn)
    if set(allc) - set(tips.index):
        raise ValueError(f"{fn}: leaves missing from tips.tsv: {sorted(set(allc) - set(tips.index))[:3]}")
    g = tips.group
    otype = lambda n: re.match(r"^OUT_([A-Za-z]+RS)\|", n).group(1)
    r0 = min(n for n in allc if g[n] == "outgroup" and otype(n) in IVL)
    cl = {(k if r0 not in k else allc - k): v for k, v in lab.items()}
    ml = frozenset(n for n in allc if g[n] == "MetRS-L")
    if ml not in cl:
        raise ValueError(f"{fn}: MetRS-L is not a clade")
    par = min((c for c in cl if ml < c), key=len)
    sis = sorted(par - ml)
    m2, npl = {n for n in allc if g[n] == "MetRS2"}, {n for n in allc if g[n] == "NP"}
    pl = "nested within MetRS2" if set(sis) < m2 else "sister to MetRS2" if set(sis) in (m2, m2 | npl) else "other"
    return dict(leaves=sis, groups={k: int(v) for k, v in g[sis].value_counts().items()}, genomes=sorted(" ".join(n.split("|")[1:3]) for n in sis),
                mags=all(str(tips.isolate[n]) == "False" for n in sis), support=_uf_sh(cl[par]), metrsl_support=_uf_sh(cl[ml]), placement=pl)


def superseded_run(run):
    """A run of fig3a_runs() and its superseded first run (SUPERSEDED_RUNS: same <run>.* names in another directory): UFBoot status and
    options of both logs (iqtree_log), log-likelihoods (.iqtree; the run table's must equal the current one's), whether the commands are
    the same apart from -nm and --prefix, the same leaves, and MetRS-L's immediate sister in each tree (_run_sister)."""
    r = fig3a_runs().loc[run]
    old = D.PATHS[SUPERSEDED_RUNS[run]]
    spec = next(s for s in FIG3A_TREES.values() if s["run"] == run)
    tips = _fig3a_tables(spec)[0]
    now, was = iqtree_log(r.trees, run), iqtree_log(old, run)
    fn_now, fn_was = f"{r.trees}/{run}.treefile", f"{old}/{run}.treefile"
    if _run_splits(fn_now)[0] != _run_splits(fn_was)[0]:
        raise ValueError(f"{run}: the superseded tree in {old} has other leaves")
    L_now, L_was = _iqtree_logL(f"{r.trees}/{run}.iqtree"), _iqtree_logL(f"{old}/{run}.iqtree")
    if abs(L_now - float(r.logL)) > 5e-5:
        raise ValueError(f"{run}: logL {r.logL} in the {r.table} run table vs {L_now} in {r.trees}/{run}.iqtree")
    s_now, s_was = _run_sister(fn_now, tips), _run_sister(fn_was, tips)
    if (s_now["support"], s_now["placement"]) != (r.MetRSL_plus_sister_UF_SH, r.placement):
        raise ValueError(f"{run}: MetRS-L + sister {s_now['support']}, {s_now['placement']} in {fn_now} vs {r.MetRSL_plus_sister_UF_SH}, "
                         f"{r.placement} in the run table")
    bare = lambda u: re.sub(r"\s+-nm \d+|\s+--prefix \S+", "", u["command"])
    return dict(run=run, dir=old, files=[f"{old}/{run}.{x}" for x in ("log", "iqtree", "treefile")], log=was, log_now=now, logL=L_was,
                logL_now=L_now, delta_logL=L_now - L_was, same_command_but_nm_prefix=bare(now) == bare(was), sister=s_was, sister_now=s_now)


def _sister_key(desc):
    """Category of an immediate-sister description (describe_sister formats) for the tally across runs: the description itself for
    MetRS2 of MAGs and for group counts, else its kind (the archaeo-eukaryotic group, NP ligases, all MetRS2 differ in their counts
    between taxon sets). All of MetRS2, with the NP ligases or without (runs without them), is one category, 'all MetRS2'; fig3a_sister_tally checks that the NP ligases are in it exactly where the run has them."""
    for pat, k in ((r"archaeo-eukaryotic MetRS2 group \(.*\)", "archaeo-eukaryotic"), (r"NP ligases \(\d+\)", "NP"),
                   (r"all MetRS2 \+ NP ligases \(\d+ \+ \d+\)", "all MetRS2"), (r"all MetRS2 \(\d+\)", "all MetRS2")):
        if re.fullmatch(pat, desc):
            return k, k
    m = re.fullmatch(r"MetRS2 of (.+) \((MAGs?)\)", desc)
    return (desc, "MAGs") if m else (desc, "groups")


def fig3a_sister_tally(a):
    """MetRS-L's immediate sister in every run of fig3a_runs() (all alignments, taxon sets and models), tallied by _sister_key; marks
    the category of the drawn tree's run. For 'all MetRS2': with_np = runs whose sister includes the NP ligases, which must be the
    runs whose tree has them."""
    runs = fig3a_runs()
    keys = {run: _sister_key(r.immediate_sister) for run, r in runs.iterrows()}
    k0 = _sister_key(a["run"].immediate_sister)[0]
    cats = []
    for k in dict.fromkeys(v[0] for v in keys.values()):
        rr = [run for run, v in keys.items() if v[0] == k]
        kind = keys[rr[0]][1]
        m = re.fullmatch(r"MetRS2 of (.+) \((MAGs?)\)", k) if kind == "MAGs" else None
        cats.append(dict(key=k, kind=kind, n=len(rr), runs=sorted(rr), drawn=k == k0, genomes=m.group(1).split(" + ") if m else None,
                         descriptions=sorted({runs.immediate_sister[x] for x in rr})))
        if kind == "all MetRS2":
            wn = {x: "+ NP ligases" in runs.immediate_sister[x] for x in rr}
            hn = {x: any(n.startswith("NP_") for n in _run_splits(f"{runs.trees[x]}/{x}.treefile")[0]) for x in rr}
            if wn != hn:
                raise ValueError(f"sister tally: 'all MetRS2' runs whose sister has the NP ligases {wn} vs runs with NP ligases {hn}")
            cats[-1].update(with_np=sum(wn.values()))
    cats.sort(key=lambda c: (-c["n"], not c["drawn"]))
    if sum(c["drawn"] for c in cats) != 1:
        raise ValueError("sister tally: the drawn run's sister is not one category")
    return dict(n_runs=len(runs), categories=cats)


def fig3a_np_runs(a):
    """The NP ligases of tree a in every run that has them (fig3a_runs(); <run>.treefile as IQ-TREE wrote it, labels SH-aLRT/UFBoot):
    are they one split (a clade in any rooting outside them), its UFBoot/SH-aLRT, and the MetRS-L leaves inside their smallest clade
    (rooted on a MetRS1 leaf; none when they are a split). Runs without them are listed, not tested."""
    tp = a["tips"]
    npl = frozenset(tp.index[tp.group == "NP"])
    if not npl:
        raise ValueError(f"{a['spec']['file']}: no NP ligase leaves")
    nd = _clade_node(a["tree"], npl)
    out = dict(n=len(npl), leaves=[n for n in tp.index if n in npl], labels=[tp.display_label[n].split(" [")[0].split("_")[0] for n in tp.index if n in npl],
               drawn_tree=dict(clade=nd is not None, support_UF_SH=nd.name if nd is not None else None), runs={}, runs_without_np=[])
    for run, r in fig3a_runs().iterrows():
        fn = f"{r.trees}/{run}.treefile"
        lv = _run_splits(fn)[0]
        if not npl & lv:
            out["runs_without_np"].append(run)
            continue
        if npl - lv:
            raise ValueError(f"run {run}: {len(npl & lv)} of the {len(npl)} NP ligases")
        lab = _split_label(fn, npl)
        inside = []
        if lab is None:                                   # not one split: the MetRS-L leaves in their smallest clade (rooted on a MetRS1 leaf)
            t = Phylo.read(fn, "newick")
            t.root_with_outgroup(next(x for x in t.get_terminals() if x.name.startswith("MetRS1|")))
            inside = sorted(x.name for x in t.common_ancestor([x for x in t.get_terminals() if x.name in npl]).get_terminals() if x.name.startswith("MRSL"))
        out["runs"][run] = dict(table=r.table, taxon_set=r.taxon_set, model=r.model, clade=lab is not None,
                                support_UF_SH=_uf_sh(lab) if lab is not None else None, metrsl_inside=len(inside))
    rn = out["runs"]
    out.update(n_runs=len(rn), n_clade=sum(v["clade"] for v in rn.values()), n_metrsl_inside=sum(v["metrsl_inside"] > 0 for v in rn.values()),
               support_range=sorted({v["support_UF_SH"] for v in rn.values() if v["support_UF_SH"]}, key=lambda s: tuple(float(x) for x in s.split("/"))))
    return out


def _pair_in_tree(a, genomes):
    """Where the MetRS2 leaves of `genomes` ('<phylum> <genus code>', leaf fields 1-2) sit in tree a: one clade (its UFBoot/SH-aLRT),
    inside the MetRS2 clade (where MetRS2 without MetRS-L is one), MetRS-L's immediate sister or not."""
    tp = a["tips"]
    lv = [n for n in tp.index if tp.group[n] == "MetRS2" and " ".join(n.split("|")[1:3]) in genomes]
    if sorted(" ".join(n.split("|")[1:3]) for n in lv) != sorted(genomes):
        raise ValueError(f"Fig 3A ({a['spec']['file']}): MetRS2 leaves of {genomes}: {lv}")
    nd = _clade_node(a["tree"], set(lv))
    sis = {x.name for x in a["nodes"]["MetRS-L+sister"].get_terminals()} - a["sets"]["MetRS-L"]
    return dict(leaves=lv, clade=nd is not None, support=nd.name if nd is not None else None,
                inside_metrs2_alone=a["nodes"]["MetRS2 alone"] is not None and set(lv) < a["sets"]["MetRS2 alone"], metrsl_sister=sis == set(lv))


def _fig3a_num(a):
    """JSON-safe summary of fig3a_tree() for the registry."""
    sp, m2k = a["support"], a["m2key"]
    return dict(tree=a["spec"]["file"], source=a["spec"]["by"], np_ligases=a["spec"]["np"], m2_key=m2k, model=a["run"].model,
                alignment=a["run"].alignment, taxon_set=a["run"].taxon_set, logL=float(a["run"].logL), root=a["root_note"], root_split=a["root"],
                n_tips=len(a["tips"]), groups=a["counts"],
                supports={k: sp[k] for k in ("MetRS-L", "KASSS", "KMSKS", "MetRS-L+sister", m2k, "MetRS1")}
                | ({"MetRS2 alone": sp["MetRS2 alone"]} if a["nodes"]["MetRS2 alone"] is not None else {}),
                MetRS2_alone_monophyletic=a["nodes"]["MetRS2 alone"] is not None, key_nodes_marked=_fig3a_key_nodes(a),
                n_leaves={k: len(a["sets"][k]) for k in ("MetRS-L", "KASSS", "KMSKS", m2k, "MetRS1")}
                | {"MetRS-L+sister": len(a["nodes"]["MetRS-L+sister"].get_terminals())}
                | ({"MetRS2 alone": len(a["sets"]["MetRS2 alone"])} if a["nodes"]["MetRS2 alone"] is not None else {}),
                sister=a["sister"], sister_label=a["key_nodes"]["MetRS-L+sister"]["label"], immediate_sister=a["run"].immediate_sister,
                sister_kind=a["sister_kind"], sister_is_m2=a["sister_is_m2"], sister_detail=a["sister_detail"],
                sister_strong=_strong(sp["MetRS-L+sister"]), placement=a["run"].placement, metrsl_route_status=a["route_status"],
                outgroups=a["outgroups"], ecoli=a["ecoli"])


FIG3A_COL = {"MetRS1": PAL["metrs1"], "MetRS2": PAL["metrs2"], "MetRS-L": PAL["metrsl"], "NP": PAL["np"], "outgroup": PAL["outgroup"]}
FIG3A_SUB = {"KASSS": PAL["metrsl_mid"], "KMSKS": PAL["metrsl"]}
FIG3A_RS = {"routeless": RL, "bearing": BEARING, "other": UNKNOWN}       # host route status of MetRS-L tips (not_HQ / unknown: 'other')


FIG3A_STRONG = dict(UFBoot=95, SH_aLRT=80)       # filled node circle: UFBoot >= 95 and SH-aLRT >= 80 (the usual IQ-TREE thresholds); open = weaker
FIG3A_SCALE = 1.0                                 # scale bar, substitutions/site
FIG3A_KEY_TOP = 11.0                              # mm above the panel's bottom edge kept free of labels: the key (top line 9.6 mm) and scale bar
FIG3A_EDGE_L = 1.0                                # mm kept free of labels at the panel's left side: it is the page's left edge in Fig 3 and ED5
                                                  # (trim safety, as layout_check --edge 0.8); the hand-placed labels lie further in
NUMWORD = {2: "two", 3: "three", 4: "four", 5: "five"}


def _strong(s):
    uf, sh = (float(v) for v in s.split("/"))
    return uf >= FIG3A_STRONG["UFBoot"] and sh >= FIG3A_STRONG["SH_aLRT"]


def _fig3a_key_nodes(a):
    """The marked key nodes of tree a, in labelling order: MetRS-L, MetRS-L + its immediate sister (unless that is the MetRS2 + MetRS-L
    (+ NP) node), MetRS2 + MetRS-L (+ NP), MetRS2 without MetRS-L where it is a clade, MetRS1."""
    return [k for k in ("MetRS-L", "MetRS-L+sister", a["m2key"], "MetRS2 alone", "MetRS1")
            if not (k == "MetRS-L+sister" and a["sister_is_m2"]) and not (k == "MetRS2 alone" and a["nodes"][k] is None)]


def _group_of_nodes(t, grp):
    """id(node) -> its group if every leaf below belongs to one group, else None."""
    out = {}
    for c in t.find_clades(order="postorder"):
        if c.is_terminal():
            out[id(c)] = grp[c.name]
        else:
            g_ = {out[id(ch)] for ch in c.clades}
            out[id(c)] = g_.pop() if len(g_) == 1 and None not in g_ else None
    return out


def _fig3a_circular(ax, a, R_TREE=24.0, cx=37.5, cy=40.0, rot=0.0):
    """Rooted placement tree, circular: branches coloured by group where a subtree is one group; rings = group, MetRS-L subtype, host route
    status of MetRS-L tips; key nodes marked (filled = UFBoot >= 95 and SH-aLRT >= 80, open = weaker) and labelled UFBoot/SH-aLRT.
    Drawn in mm from the tree centre; (cx, cy) = centre in mm from the panel box's left/top."""
    t = a["tree"]
    t.ladderize()
    tp, grp = a["tips"], a["tips"].group
    lay = TP.layout(t)
    tips = lay["tips"]; N = len(tips)
    names = [x.name for x in tips]
    depth = lay["depth"]
    dtips = np.array([depth[lay["idx"][id(x)]] for x in tips])
    srt = np.sort(dtips)[::-1]
    cap = srt[1] * 1.04 if srt[0] > 1.2 * srt[1] else srt[0]          # a single outlying branch is shortened (marked //)
    cut = [x for x, d_ in zip(tips, dtips) if d_ > cap]
    rs = R_TREE / cap
    ml = [k for k, n in enumerate(names) if grp[n] == "MetRS-L"]
    gap = np.deg2rad(6)
    a0 = (np.mean(ml) + 0.5) / N * (2 * np.pi - gap) + np.deg2rad(rot)  # MetRS-L centred at 3 o'clock (+ rot degrees); tips run clockwise
    theta_of = lambda tt: a0 - np.asarray(tt) / N * (2 * np.pi - gap)
    pol = lambda th, r: (r * np.cos(th), r * np.sin(th))
    gnode = _group_of_nodes(t, grp)
    radial, rcol, arcs, acol = [], [], [], []
    for j, n in enumerate(lay["nodes"]):
        i = lay["par"][j]
        if i >= 0:
            radial.append((lay["tpos"][j] + 0.5, depth[i], min(depth[j], cap))); rcol.append(FIG3A_COL[gnode[id(n)]] if gnode[id(n)] else DARK)
    for n in lay["nodes"]:
        if not n.is_terminal():
            k = lay["idx"][id(n)]
            arcs.append((depth[k], lay["tmin"][k] + 0.5, lay["tmax"][k] + 0.5)); acol.append(FIG3A_COL[gnode[id(n)]] if gnode[id(n)] else DARK)
    segs = TP.circular_segments(np.array(radial), np.array(arcs), theta_of, rscale=rs)
    ax.add_collection(LineCollection(segs, colors=rcol + acol, linewidths=0.3, capstyle="butt", rasterized=True, zorder=2))
    rg0 = R_TREE + 0.8
    th_t = theta_of(np.arange(N) + 0.5)                                 # tip extensions to the rings (light)
    ext = [[pol(th, min(d_, cap) * rs + 0.25), pol(th, rg0 - 0.2)] for th, d_ in zip(th_t, dtips) if min(d_, cap) * rs + 0.25 < rg0 - 0.4]
    ax.add_collection(LineCollection(ext, colors=LIGHT, linewidths=0.12, rasterized=True, zorder=1))
    for x in cut:                                                       # break mark on each shortened branch
        k = names.index(x.name); th = theta_of(k + 0.5)
        r_ = (cap * rs + depth[lay["par"][lay["idx"][id(x)]]] * rs) / 2
        u_, v_ = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
        for dr in (-0.3, 0.3):
            p_ = u_ * (r_ + dr)
            ax.plot(*np.array([p_ - 0.6 * v_ - 0.25 * u_, p_ + 0.6 * v_ + 0.25 * u_]).T, color=INK, lw=0.4, zorder=4, solid_capstyle="butt")
    blank_ax(ax); ax.set_aspect("equal")
    W, H = ax_mm(ax)
    ax.set_xlim(-cx, W - cx); ax.set_ylim(-(H - cy), cy)

    def ring(r0, w, colors):
        pts, cs = [], []
        for k0, k1, c in TP.ring_runs(colors):
            if c is not None:
                pts.append(Wedge((0, 0), r0 + w, np.rad2deg(theta_of(k1 + 1)), np.rad2deg(theta_of(k0)), width=w)); cs.append(c)
        ax.add_collection(PatchCollection(pts, facecolors=cs, edgecolors="none", zorder=3))
    rs0, rr0 = rg0 + 1.7, rg0 + 3.0
    ring(rg0, 1.4, [FIG3A_COL[grp[n]] for n in names])
    ring(rs0, 1.0, [FIG3A_SUB[tp.metrsl_subtype[n]] if grp[n] == "MetRS-L" else None for n in names])
    ring(rr0, 1.0, [FIG3A_RS.get(tp.route_status[n], FIG3A_RS["other"]) if grp[n] == "MetRS-L" else None for n in names])
    R_out = rr0 + 1.0
    # ---- key nodes: marker + UFBoot/SH-aLRT (one marker where MetRS-L + sister is the MetRS2 + MetRS-L (+ NP) node). MetRS2 without
    # MetRS-L is marked where it is a clade (the converged no-NP C60 tree,): its support says whether MetRS-L
    # lies beside MetRS2 or inside it
    def node_xy(nd):
        k = lay["idx"][id(nd)]
        return pol(theta_of(lay["tpos"][k] + 0.5), depth[k] * rs)
    labs = {}
    for k in _fig3a_key_nodes(a):
        nd = a["nodes"][k]; s_ = a["support"][k]; x_, y_ = node_xy(nd)
        ok = _strong(s_)
        ax.scatter([x_], [y_], s=9, facecolors=INK if ok else "white", edgecolors=INK, lw=0.5, zorder=6)
        labs[k] = (x_, y_, s_, ok)
    return dict(theta_of=theta_of, names=names, lay=lay, rs=rs, cap=cap, cut=[x.name for x in cut], R_out=R_out, nodes=labs, pol=pol,
                rg0=rg0, rs0=rs0, rr0=rr0, N=N, gap=gap, a0=a0)


def _seg_hits_box(p, q, b, eps=0.05):
    """True if the segment p-q passes through the box b = (x0, y0, x1, y1) shrunk by eps (Liang-Barsky clipping)."""
    x0, y0, x1, y1 = b[0] + eps, b[1] + eps, b[2] - eps, b[3] - eps
    if x0 >= x1 or y0 >= y1:
        return False
    t0, t1 = 0.0, 1.0
    dx, dy = q[0] - p[0], q[1] - p[1]
    for pp, qq in ((-dx, p[0] - x0), (dx, x1 - p[0]), (-dy, p[1] - y0), (dy, y1 - p[1])):
        if pp == 0:
            if qq < 0:
                return False
            continue
        r = qq / pp
        if pp < 0:
            t0 = max(t0, r)
        else:
            t1 = min(t1, r)
        if t0 > t1:
            return False
    return True


def _segs_cross(p1, p2, q1, q2):
    """True if the segments p1-p2 and q1-q2 cross (proper intersection)."""
    o = lambda a_, b_, c_: np.sign((b_[0] - a_[0]) * (c_[1] - a_[1]) - (b_[1] - a_[1]) * (c_[0] - a_[0]))
    return o(p1, p2, q1) * o(p1, p2, q2) < 0 and o(q1, q2, p1) * o(q1, q2, p2) < 0


def _leader(t_, box):
    """(start, end) of an annotation's leader, in the box's units: from the text box at relpos to the annotated point."""
    rp = t_.arrowprops.get("relpos", (0.5, 0.5))
    return (box[0] + rp[0] * (box[2] - box[0]), box[1] + rp[1] * (box[3] - box[1]))


def _texts_clear(ax, what, pad=0.15):
    """Raises if two texts of ax overlap (pad mm), a text leaves the panel box, a leader line (annotation arrow) runs through another
    text, or two leaders cross: a hard layout check for the tree panels."""
    import matplotlib.text as mtext
    ax.figure.canvas.draw()
    r_ = ax.figure.canvas.get_renderer()
    W, H = ax_mm(ax)
    inv = ax.transAxes.inverted()
    bx, legs = [], []
    for t_ in ax.texts:
        if not t_.get_visible() or not t_.get_text().strip():
            continue
        b = mtext.Text.get_window_extent(t_, r_).transformed(inv)
        bx.append((t_.get_text(), (b.x0 * W, b.y0 * H, b.x1 * W, b.y1 * H)))
        if isinstance(t_, mtext.Annotation) and t_.arrowprops is not None:
            q = inv.transform(ax.transData.transform(t_.xy)) * (W, H)
            legs.append((len(bx) - 1, _leader(t_, bx[-1][1]), tuple(q)))
    bad = [f"{s1!r} leaves the panel box" for s1, b in bx if b[0] < -0.01 or b[1] < -0.01 or b[2] > W + 0.01 or b[3] > H + 0.01]
    for i, (s1, b1) in enumerate(bx):
        bad += [f"{s1!r} overlaps {s2!r}" for s2, b2 in bx[i + 1:]
                if b1[0] - pad < b2[2] and b2[0] - pad < b1[2] and b1[1] - pad < b2[3] and b2[1] - pad < b1[3]]
    for i, p, q in legs:
        bad += [f"the leader of {bx[i][0]!r} runs through {s2!r}" for j, (s2, b2) in enumerate(bx) if j != i and _seg_hits_box(p, q, b2)]
    bad += [f"the leaders of {bx[i][0]!r} and {bx[j][0]!r} cross" for n_, (i, p, q) in enumerate(legs) for j, p2, q2 in legs[n_ + 1:]
            if _segs_cross(p, q, p2, q2)]
    if bad:
        raise ValueError(f"{what}: " + "; ".join(bad))


def _fig3a_labels(ax, a, o, sb_at=None):
    """Group, clade, reference and support labels around the circular tree, the ring/marker key and the scale bar (mm from the centre).
    Each label takes the first clear place from a short list whose first entry is its hand-placed spot of the 2026-12-08 drawing (so
    that tree is drawn exactly as then): inside the panel, above the key strip, clear of every label and leader placed before it, group
    labels clear of the rings and the sister arc, leaders short (<= 16 mm) and through no label, FIG3A_EDGE_L off the left side;
    raises if no place is clear.
    _texts_clear then checks the finished panel."""
    import matplotlib.text as mtext
    names, theta_of, pol, R_out, rg0 = o["names"], o["theta_of"], o["pol"], o["R_out"], o["rg0"]
    tp, grp = a["tips"], a["tips"].group
    W, H = ax_mm(ax); x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    runs = TP.ring_runs([grp[n] for n in names])
    tdeg = lambda k: np.rad2deg(theta_of(k + 0.5))
    n_ = {g: int((grp == g).sum()) for g in FIG3A_COL}
    sis = [k for k, n in enumerate(names) if n in {x.name for x in a["nodes"]["MetRS-L+sister"].get_terminals()} and grp[n] != "MetRS-L"]
    big2 = max((r for r in runs if r[2] == "MetRS2"), key=lambda r: r[1] - r[0])
    rend = ax.figure.canvas.get_renderer()
    toD = ax.transData.inverted()
    PAD, LEAD = 0.15, 16.0
    boxes = [(x0, y0, x1, y0 + FIG3A_KEY_TOP)] + [(x_ - 0.55, y_ - 0.55, x_ + 0.55, y_ + 0.55) for x_, y_, _, _ in o["nodes"].values()]
    legs = []
    # outer edge of what is drawn at each tip angle: the group ring, over MetRS-L the subtype and route rings, over the sister the arc
    edge = np.array([R_out if grp[n] == "MetRS-L" else rg0 + 1.4 for n in names])
    if not a["sister_is_m2"]:
        edge[sis] = np.maximum(edge[sis], rg0 + 2.1)

    def ring_gap(b):
        """Smallest distance (mm) from the box outline to the outer edge of what is drawn under it (negative: overlap)."""
        xs = np.r_[np.linspace(b[0], b[2], 25), np.full(9, b[2]), np.linspace(b[2], b[0], 25), np.full(9, b[0])]
        ys = np.r_[np.full(25, b[1]), np.linspace(b[1], b[3], 9), np.full(25, b[3]), np.linspace(b[3], b[1], 9)]
        tt = np.mod(o["a0"] - np.arctan2(ys, xs), 2 * np.pi) / (2 * np.pi - o["gap"]) * o["N"]     # tip position under each point
        k = np.floor(tt).astype(int)
        inr = k < o["N"]                                                  # points over the 6-degree gap have no ring
        return float(np.min(np.hypot(xs, ys)[inr] - edge[k[inr]])) if inr.any() else np.inf

    def put(what, cands, make, ring=0.2, texts=(None,)):
        """First clear (text, spot): texts in order (None: make's own text), each over all spots of cands; the label is
        make(*spot, text). ring = the smallest gap (mm) kept to the rings and the sister arc (None: no ring test, inside the tree)."""
        for i_, (s_, c) in enumerate((s_, c) for s_ in texts for c in cands):
            t_ = make(*c[:4], s_, c[4] if len(c) > 4 else None)
            ann = isinstance(t_, mtext.Annotation)
            if ann:
                t_.update_positions(rend)
            e_ = mtext.Text.get_window_extent(t_, rend).transformed(toD)
            b = (e_.x0, e_.y0, e_.x1, e_.y1)
            lg = (_leader(t_, b), tuple(t_.xy)) if ann else None
            fits = (b[0] >= x0 + FIG3A_EDGE_L - 0.01 and b[1] >= y0 - 0.01 and b[2] <= x1 + 0.01 and b[3] <= y1 + 0.01
                    and not any(b[0] - PAD < q[2] and q[0] - PAD < b[2] and b[1] - PAD < q[3] and q[1] - PAD < b[3] for q in boxes)
                    and not any(_seg_hits_box(p, q, b) for p, q in legs) and (ring is None or ring_gap(b) >= ring)
                    and (lg is None or (np.hypot(lg[0][0] - lg[1][0], lg[0][1] - lg[1][1]) <= LEAD
                                        and not any(_seg_hits_box(*lg, q) for q in boxes) and not any(_segs_cross(*lg, *l2) for l2 in legs))))
            if fits:
                boxes.append(b)
                if lg:
                    legs.append(lg)
                return t_
            if i_ == 0 and os.environ.get("FIG3A_DEBUG"):
                print(f"[fig3a] {what!r}: first spot rejected; box {np.round(b, 2).tolist()}, ring gap {ring_gap(b):.3f} mm, "
                      f"leader {None if lg is None else round(float(np.hypot(lg[0][0] - lg[1][0], lg[0][1] - lg[1][1])), 2)} mm", flush=True)
            t_.remove()
        raise ValueError(f"Fig 3A ({a['spec']['file']}): no clear place for the label {what!r}")

    def hv(deg):
        c_, s_ = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
        return ("left" if c_ > 0.3 else "right" if c_ < -0.3 else "center"), ("bottom" if s_ > 0.3 else "top" if s_ < -0.3 else "center")

    def radial(deg, r, ha, va, rs=(0.0, 1.5, 3.0), ds=(0, -4, 4, -8, 8, -12, 12, -16, 16), lead=None):
        """The hand-placed spot first, then the angle's own alignment at r + rs, deg + ds; then, with lead = a tip index, spots
        further out with a leader to that tip."""
        out = [(deg, r, ha, va)] + [(deg + d_, r + r_) + hv(deg + d_) for r_ in rs for d_ in ds]
        if lead is not None:
            out += [(tdeg(lead) + d_, rg0 + r_) + hv(tdeg(lead) + d_) + (lead,) for r_ in (5.0, 7.0, 9.5)
                    for d_ in (0, -8, 8, -16, 16, -24, 24, -32, 32, -40, 40)]
        return out

    def near(k, first):
        """Spots for a label with a leader to tip k: the hand-placed one, then radially outside the tip."""
        return [first] + [(tdeg(k) + d_, rg0 + r_) + hv(tdeg(k) + d_) for r_ in (4.0, 6.0, 8.5) for d_ in (0, 6, -6, 12, -12)]

    def txt(deg, r, s, ha, va, target=None, **kw):
        """Text at polar (deg, r mm); target = tip index: a leader from just outside the group ring at that tip."""
        x_, y_ = pol(np.deg2rad(deg), r)
        if target is None:
            return ax.text(x_, y_, s, fontsize=FS_TINY, color=INK, ha=ha, va=va, zorder=7, linespacing=1.05, **kw)
        xa, ya = pol(theta_of(target + 0.5), rg0 + 1.6)
        rp = ({"right": 1.0, "left": 0.0}.get(ha, 0.5), 0.5)          # leader from the label's anchored end, not its centre
        return ax.annotate(s, xy=(xa, ya), xytext=(x_, y_), fontsize=FS_TINY, color=INK, ha=ha, va=va, zorder=7, linespacing=1.05,
                           arrowprops=dict(arrowstyle="-", lw=0.4, color=INK2, shrinkA=0.5, shrinkB=0, relpos=rp), **kw)
    mid = lambda ks: (min(ks) + max(ks)) / 2
    m1 = [k for k, n in enumerate(names) if grp[n] == "MetRS1"]
    s1 = f"MetRS1 ({n_['MetRS1']})"
    put(s1, radial(tdeg(mid(m1)), rg0 + 2.2, "right", "top", lead=mid(m1)), lambda d_, r_, ha, va, _, tg: txt(d_, r_, s1, ha, va, target=tg))
    m2 = [k for k in range(big2[0], big2[1] + 1) if a["sister_is_m2"] or k not in sis]    # the MetRS2 label stays off the sister arc
    n2 = sum(r[2] == "MetRS2" for r in runs)
    s2 = f"MetRS2 ({n_['MetRS2']}" + (f", {NUMWORD[n2]} arcs)" if n2 > 1 else ")")
    put(s2, radial(tdeg(mid(m2)), rg0 + 2.0, "center", "bottom", lead=mid(m2)), lambda d_, r_, ha, va, _, tg: txt(d_, r_, s2, ha, va, target=tg))
    npk = [k for k, n in enumerate(names) if grp[n] == "NP"]
    ec = [k for k, n in enumerate(names) if n.startswith("REFM2|Ecoli|")]
    xy_ = lambda x_, y_: (np.rad2deg(np.arctan2(y_, x_)), np.hypot(x_, y_))
    # upper left, stacked so that the two leaders do not cross (NP tips sit above E. coli's in the C60 tree)
    if npk:
        sn = f"NP ligases ({n_['NP']})"
        put(sn, near(mid(npk), xy_(-11.5, rg0 + 8.6) + ("right", "center")), lambda d_, r_, ha, va, _, tg: txt(d_, r_, sn, ha, va, target=mid(npk)))
    if ec:
        put("E. coli MetRS", near(ec[0], xy_(-14.5, rg0 + 4.0) + ("right", "center")),
            lambda d_, r_, ha, va, _, tg: txt(d_, r_, italic_species("E. coli MetRS"), ha, va, target=ec[0], math_fontfamily="custom"))
    og = [k for k, n in enumerate(names) if grp[n] == "outgroup"]
    ot = a["outgroups"]["types"]                         # root types first, then the others; the legend gives the root
    two = lambda ts: [f"Outgroups: {', '.join(ts[:2])},\n{', '.join(ts[2:])}" if len(ts) > 2 else f"Outgroups: {', '.join(ts)}",
                      "Outgroups:\n" + ",\n".join(", ".join(ts[i:i + 2]) for i in range(0, len(ts), 2)),
                      "Outgroups:\n" + ",\n".join(ts)]           # narrowest last: one type per line (an arc near the panel's side)
    og_runs = [(k0, k1) for k0, k1, g in runs if g == "outgroup"]
    if len(og_runs) == 1:                                # one grey arc (the C60 tree): one label
        put("outgroups", radial(tdeg(mid(og)), rg0 + 2.2, "left", "top", lead=mid(og)), lambda d_, r_, ha, va, s_, tg: txt(d_, r_, s_, ha, va, target=tg),
            texts=two(ot))
    else:                                                # the outgroups split around the circle: a label per grey arc, with its types
        otp = lambda n: re.match(r"^OUT_([A-Za-z]+RS)\|", n).group(1)
        for k0, k1 in og_runs:
            ts = [x for x in ot if any(otp(names[k]) == x for k in range(k0, k1 + 1))]
            d0 = tdeg((k0 + k1) / 2)
            put(f"outgroups {ts}", radial(d0, rg0 + 2.2, *hv(d0), lead=(k0 + k1) / 2), lambda d_, r_, ha, va, s_, tg: txt(d_, r_, s_, ha, va, target=tg),
                texts=two(ts))
    printed = {}
    for st in ("KMSKS", "KASSS"):
        ks = [k for k, n in enumerate(names) if grp[n] == "MetRS-L" and tp.metrsl_subtype[n] == st]
        sst = f"{st}-type\nMetRS-L ({len(ks)})"          # supports in the legend, not on the tree
        put(st, radial(tdeg(mid(ks)), R_out + 1.0, "left", "center", rs=(0.0, 1.0), ds=(0, 3, -3, 6, -6)),
            lambda d_, r_, ha, va, _, tg: txt(d_, r_, sst, ha, va), ring=-0.1)     # may touch the route ring with the empty descent of '100/100'
        printed[st] = a["support"][st]
    sk = a["sister_kind"]
    if not a["sister_is_m2"]:          # the sister is part of a group: grey arc over its tips and a label (else the MetRS2 label covers it)
        if sis != list(range(min(sis), max(sis) + 1)):
            raise ValueError(f"Fig 3A ({a['spec']['file']}): MetRS-L's sister tips are not contiguous around the circle")
        if sk["kind"] == "archaeo-eukaryotic":
            ss = [f"Archaeo-eukaryotic\nMetRS2 ({len(sis)}), incl.\nhuman and yeast\ncytoplasmic MetRS"]      # 4 lines: clear of B
        elif sk["kind"] == "MAGs":     # short; the legend names the genomes
            k_ = len(sis)
            ss = [f"MetRS2 of {NUMWORD.get(k_, k_)} MAGs" if k_ > 1 else "MetRS2 of a MAG"]
            ss += [ss[0].replace(" of ", " of\n")]
        elif sk["kind"] == "groups":
            ss = [f"MetRS-L's sister\n({len(sis)}: " + ", ".join(f"{v} {k}" for k, v in sk["groups"].items()) + ")"]
        else:
            raise ValueError(f"Fig 3A ({a['spec']['file']}): no label for MetRS-L's sister {a['sister_desc']!r}")
        th_ = theta_of(np.linspace(min(sis), max(sis) + 1, 60))
        ax.plot(*pol(th_, rg0 + 1.9), color=INK2, lw=0.5, zorder=5, solid_capstyle="butt")
        put("sister", radial(tdeg(mid(sis)), rg0 + 2.6, "left", "bottom", ds=(0, -5, 5, -10, 10), lead=mid(sis)),
            lambda d_, r_, ha, va, s_, tg: txt(d_, r_, s_, ha, va, target=tg), texts=ss)
    # key-node supports: not printed on the tree; filled circle = UFBoot >= 95 and SH-aLRT >= 80, open = lower support.
    # The values (checked against key_nodes.tsv) go to the legend.
    for k, (x_, y_, s_, ok) in o["nodes"].items():
        printed[k] = s_
    if a["sister_is_m2"]:
        printed["MetRS-L+sister"] = printed[a["m2key"]]
    # key (bottom left) and scale bar (bottom right)
    sb_key = sb_at == "key"                                   # the scale bar as the key's last row, under the tree
    kx, yy = x0 + 1.5, y0 + (10.4 if sb_key else 9.6)
    sw = lambda xx, yy, c: ax.add_patch(Rectangle((xx, yy - 0.75), 2.0, 1.5, fc=c, ec="none", zorder=7))
    rows = [[("head", "Host:"), (RL, "route-less"), (BEARING, "route-bearing"), (UNKNOWN, "not assessed")],
            [("head", "Subtype:"), (FIG3A_SUB["KASSS"], "KASSS"), (FIG3A_SUB["KMSKS"], "KMSKS")],
            [("node", INK, f"UFBoot ≥ {FIG3A_STRONG['UFBoot']} and SH-aLRT ≥ {FIG3A_STRONG['SH_aLRT']}"), ("node", "white", "lower support")]]
    hw = max(text_mm(it[1], FS_TINY) for row in rows for it in row if it[0] == "head") + 1.2
    for row in rows:
        xx = kx
        for it in row:
            if it[0] == "head":
                ax.text(kx, yy, it[1], fontsize=FS_TINY, color=INK, ha="left", va="center", zorder=7)
                xx = kx + hw
                continue
            if it[0] == "node":
                ax.scatter([xx + 0.8], [yy], s=9, facecolors=it[1], edgecolors=INK, lw=0.5, zorder=7, clip_on=False)
                s_ = it[2]
            else:
                sw(xx, yy, it[0]); s_ = it[1]
            t_ = ax.text(xx + 2.6, yy, s_, fontsize=FS_TINY, color=INK, ha="left", va="center", zorder=7)
            if row[0][0] == "head" or s_ == "lower support":
                t_.set_gid(CONT)                     # continues 'Host:' / 'Subtype:' / the filled-circle entry
            xx += 2.6 + text_mm(s_, FS_TINY) + 2.0
        yy -= 2.6
    sb = FIG3A_SCALE
    if sb_key:                                                 # left-aligned with the key rows above it
        ax.plot([kx, kx + sb * o["rs"]], [yy, yy], color=INK, lw=0.6, solid_capstyle="butt", zorder=7)
        ax.text(kx + sb * o["rs"] + 1.2, yy, f"{sb:g} substitution per site", fontsize=FS_TINY, color=INK, ha="left", va="center", zorder=7)
    elif sb_at is None:                                        # bottom right of the box
        bx1, by = x1 - 1.0, y0 + 1.6
        ax.plot([bx1 - sb * o["rs"], bx1], [by, by], color=INK, lw=0.6, solid_capstyle="butt", zorder=7)
        ax.text(bx1, by + 0.7, f"{sb:g} substitution per site", fontsize=FS_TINY, color=INK, ha="right", va="bottom", zorder=7)
    else:                                                      # sb_at (2026-12-21): (x, y) mm of the bar's left end from the box's top left
        bx0, by = x0 + sb_at[0], y1 - sb_at[1]
        ax.plot([bx0, bx0 + sb * o["rs"]], [by, by], color=INK, lw=0.6, solid_capstyle="butt", zorder=7)
        ax.text(bx0, by + 0.7, f"{sb:g} substitution per site", fontsize=FS_TINY, color=INK, ha="left", va="bottom", zorder=7)
    # a shortened branch ('//' on the branch; ED5A's Spb40) is named in the legend (R.num 'drawing'.shortened_branches), not on the
    # page: the note collided with the key
    _texts_clear(ax, f"Fig 3A circular ({a['spec']['file']})")
    return printed


def _placement_panel(ax, R, name, fn_, geom=None, sb_at=None):
    """Draws placement tree `name` (circular, rooted as in the file) on ax and registers its sources, numbers and checks under panel
    'a' of R; returns fig3a_tree(name). Every printed support and count comes from the tree file and is checked against key_nodes.tsv
    and the run table (fig3a_tree raises on a difference; the printed supports are compared again here)."""
    a = fig3a_tree(name)
    sp = a["spec"]; pf = D.PATHS[sp["fig"]]
    R.src("a", a["file"], f"{sp['by']} placement tree ({a['run'].model}; {a['run'].taxon_set}; {len(a['tips'])} tips; internal labels "
          f"UFBoot/SH-aLRT), drawn circular, rooted as in the file", S + ":" + fn_)
    R.src("a", f"{pf}/tips.tsv", "leaf -> group (MetRS1 / MetRS2 / MetRS-L / NP / outgroup), metrsl_subtype, route_status, display_label, "
          "domain, leaf_class, isolate", S + ":" + fn_)
    R.src("a", f"{pf}/key_nodes.tsv", "clade supports (support_UFBoot_SHaLRT), leaf counts, monophyly: must equal the drawn tree", S + ":" + fn_)
    R.src("a", D.PATHS[sp["runs"]], "run table: model, taxon set, n_taxa, root note, immediate sister, supports (UF/SH): must agree", S + ":" + fn_)
    R.num("a", "tree_id", name)
    R.num("a", "tree", _fig3a_num(a))
    # a box taller than the 84 mm drawing (Fig 3A since 2026-12-09): the tree grows (radius up to +3 mm) and is centred in the extra
    # height; ED's 84 mm box is drawn exactly as before
    xh = max(0.0, ax_mm(ax)[1] - 84.0)
    rt = 24.0 + min(3.0, xh * 3.0 / 16.0)
    if geom is None:
        geom = (rt, 37.5 + (rt - 24.0) / 3.0, 40.0 + xh / 2)
    # geom (2026-12-21): (tree radius, centre x, centre y) in mm, for a box laid out around a given tree size
    o = _fig3a_circular(ax, a, R_TREE=geom[0], cx=geom[1], cy=geom[2], rot=geom[3] if len(geom) > 3 else 0.0)
    printed = _fig3a_labels(ax, a, o, sb_at=sb_at)
    arcs = collections.Counter(r[2] for r in TP.ring_runs([a["tips"].group[n] for n in o["names"]]))
    R.num("a", "drawing", dict(layout="circular", depth_cap=float(o["cap"]), shortened_branches={
        a["tips"].display_label[n]: float(next(x for x in a["tree"].get_terminals() if x.name == n).branch_length) for n in o["cut"]},
        group_arcs=dict(arcs), strong_node=FIG3A_STRONG, scale_bar=FIG3A_SCALE))
    m2k = a["m2key"]
    kv = {k: v["support"] for k, v in a["key_nodes"].items() if v["monophyletic"]}
    bad = [k for k, s_ in printed.items() if kv.get(k) != s_] + [k for k in _fig3a_key_nodes(a) + ["MetRS-L+sister", "KASSS", "KMSKS"]
                                                                if k not in printed]
    R.check("a", "MetRS-L monophyletic in the drawn tree; every printed UFBoot/SH-aLRT equals key_nodes.tsv", f"{pf}/key_nodes.tsv",
            f"MetRS-L monophyletic {a['nodes']['MetRS-L'] is not None}; printed {printed}", a["nodes"]["MetRS-L"] is not None and not bad)
    if bad:
        raise ValueError(f"Fig 3A ({name}): printed supports differ from key_nodes.tsv for {bad}: {printed} vs {kv}")
    claims = {"all_C60": {"MetRS-L": "100/100", "MetRS2+MetRS-L+NP": "99/100", "MetRS1": "99/91.5", "MetRS-L+sister": "47/73.4"}}
    if name in claims:
        cl = claims[name]
        R.check("a", f"{sp['key']}: " + "; ".join(f"{k} {v}" for k, v in cl.items()) + " (from key_nodes.tsv)",
                "analysis notes", "; ".join(f"{k} {a['support'][k]}" for k in cl), all(a["support"][k] == v for k, v in cl.items()))
    rr_ = fig3a_runs().loc[sp["run"]]
    ufb = iqtree_log(rr_.trees, sp["run"])
    R.src("a", ufb["log"], "IQ-TREE log of the drawn run: UFBoot convergence warning ('bootstrap analysis did not converge'), tree-search "
          "iterations, -B / -nm", S + ":" + fn_)
    R.num("a", "ufboot", ufb)
    tally = fig3a_sister_tally(a)
    R.num("a", "sister_tally", tally)
    if name == "noNP_C60":       # the values for the converged no-NP C60 tree (-nm 5000)
        cs = {"MetRS-L": ("100/100", 70), "MetRS-L+sister": ("100/100", 189), "MetRS2+MetRS-L": ("100/100", 189), "MetRS2 alone": ("63/95.2", 119),
              "MetRS1": ("100/99.9", 168), "KASSS": ("100/100", 45), "KMSKS": ("100/99.8", 25)}
        nl = lambda k: len(a["nodes"][k].get_terminals()) if k == "MetRS-L+sister" else len(a["sets"][k])
        W9 = "analysis notes"
        R.check("a", f"{sp['key']}: " + "; ".join(f"{k} {v} ({n})" for k, (v, n) in cs.items()) + "; immediate sister = all MetRS2, the MetRS2 + MetRS-L "
                "node; MetRS2 alone weak (open circle); 368 leaves (from the new key_nodes.tsv)", W9,
                "; ".join(f"{k} {a['support'][k]} ({nl(k)})" for k in cs) + f"; sister {a['sister_desc']!r}, the MetRS2 + MetRS-L node "
                f"{a['sister_is_m2']}; MetRS2 alone drawn {'MetRS2 alone' in printed}, filled {_strong(a['support']['MetRS2 alone'] or '0/0')}; "
                f"{len(a['tips'])} leaves",
                all((a["support"][k], nl(k)) == v for k, v in cs.items() if a["support"][k] is not None) and all(a["support"][k] for k in cs)
                and a["sister_is_m2"] and a["sister_desc"] == "all MetRS2 (119)" and "MetRS2 alone" in printed
                and not _strong(a["support"]["MetRS2 alone"]) and len(a["tips"]) == 368)
        oc = a["outgroups"]["others"]["placement"]
        R.check("a", "root unchanged at the IleRS/ValRS/LeuRS split (8 | 360); the 3 CysRS leaves still sister to the whole MetRS family "
                "", W9, f"root {sorted(a['root']['children'])}; {a['outgroups']['others']['n']} {a['outgroups']['others']['types']} "
                f"leaves: clade {oc['monophyletic']} ({oc['support']}), sister to the ingroup {oc['sister_to_ingroup']}",
                sorted(a["root"]["children"]) == [8, 360] and a["outgroups"]["others"]["n"] == 3 and oc["monophyletic"] and oc["sister_to_ingroup"])
        pr = _pair_in_tree(a, PAIR_GENOMES)
        R.num("a", "mag_pair", pr)
        R.check("a", f"the {' / '.join(PAIR_GENOMES)} MetRS2 pair sits inside MetRS2 (pair 100/99.7) and is not MetRS-L's sister in this "
                "tree ", W9, json.dumps(pr), pr["clade"] and pr["support"] == "100/99.7" and pr["inside_metrs2_alone"]
                and not pr["metrsl_sister"])
        tl = {(c["kind"], tuple(c["genomes"] or ())): c["n"] for c in tally["categories"]}
        want = {("MAGs", PAIR_GENOMES): 10, ("MAGs", PAIR_GENOMES[:1]): 6, ("all MetRS2", ()): 5, ("archaeo-eukaryotic", ()): 4, ("NP", ()): 3}
        R.check("a", "immediate sister in all 28 runs: the MetRS2 pair 10, Eisenbacteria alone 6, all MetRS2 (+ NP) 5, archaeo-eukaryotic MetRS2 group 4, "
                "NP ligases 3 (re-read from the tables)", _run_tables_where(),
                f"{tally['n_runs']} runs: " + "; ".join(f"{k[0]} {list(k[1])} {v}" for k, v in tl.items()), tally["n_runs"] == 28 and tl == want)
    R.check("a", f"immediate sister of MetRS-L ({sp['key']}): {a['sister_desc']} (key_nodes.tsv)", f"{pf}/key_nodes.tsv",
            f"{a['sister']['n']} leaves: groups {a['sister']['groups']}, domains {a['sister']['domains']}, references {a['sister']['references']}",
            bool(a["sister_ok"]), "" if a["sister_ok"] is not None else "description not parsed; leaf count and support checked")
    sr = fig3a_sister_runs(a)
    R.num("a", "sister_across_runs", sr)
    R.check("a", "MetRS-L's immediate sister 'changes between models and taxon sets'",
            _run_tables_where(),
            f"{sr['alignment']}: {sr['n_distinct']} different immediate sisters in {sr['n_runs']} runs; {sr['same_taxon_set']['taxon_set']}: "
            f"{sr['same_taxon_set']['n_distinct']} across {len(sr['same_taxon_set']['by_model'])} models; per model across taxon sets: "
            + ", ".join(f"{m} {v['n_distinct']}/{v['n_taxon_sets']}" for m, v in sr["by_taxon_set"].items()),
            sr["varies_with_model"] and sr["varies_with_taxon_set"])
    if a["ecoli"] is None:
        raise ValueError("Fig 3A: E. coli MetRS (REFM2|Ecoli|) is not a single leaf of the drawn tree")
    return a


def _nonp_checks(R, a):
    """The no-NP control is the T1_all without the NP ligases: tree leaves = T1_all_C60_rooted's minus them, and the alignment
    T1_noNP.afa = the T1_all.afa without their rows (same names, same aligned rows, same columns)."""
    b = FIG3A_TREES[ED5A_TREE]
    tips_all = _fig3a_tables(b)[0]
    la = [x.name for x in Phylo.read(f"{D.PATHS[b['fig']]}/{b['file']}", "newick").get_terminals()]
    npl = [n for n in la if tips_all.group[n] == "NP"]
    ln = set(a["tips"].index)
    fa, fn_ = f"{D.PATHS['placement_aln']}/T1_all.afa", f"{D.PATHS['placement_noNP_aln']}/T1_noNP.afa"
    A_, N_ = _fasta(fa), _fasta(fn_)
    cols = sorted({len(v) for v in A_.values()} | {len(v) for v in N_.values()})
    same = ln == set(la) - set(npl) and set(N_) == set(A_) - set(npl) == ln and all(N_[k] == A_[k] for k in N_)
    R.src("a", [fa, fn_], "alignments: the no-NP control's T1_noNP.afa must be the T1_all.afa without the NP ligase rows (same rows, "
          "same columns)", S + ":panel_a")
    R.num("a", "np_left_out", dict(leaves=npl, labels=[tips_all.display_label[n].split(" [")[0].split("_")[0] for n in npl], n_taxa_with=len(la),
                                   n_taxa=len(ln), n_columns=cols, alignment_rows_identical=bool(same)))
    R.check("a", "no-NP control: the T1_all minus the 5 NP ligases, 368 taxa, same 550 columns ", f"{fa}; {fn_}",
            f"{len(npl)} NP ligases left out; {len(ln)} of {len(la)} leaves; columns {cols}; rows identical {same}",
            same and len(npl) == 5 and len(ln) == 368 and cols == [550])
    if not same or len(cols) != 1:
        raise ValueError(f"Fig 3A no-NP: not the T1_all without the NP ligases (rows identical {same}, columns {cols})")


def panel_a(ax, R, geom=None, sb_at=None):
    """Fig 3A: the rooted MetRS-family placement tree FIG3A_TREE, circular: with NONP_3A the no-NP control (and the check
    that it is the T1_all without the NP ligases), else the T1_all_C60_rooted with them. geom: (radius, cx, cy) mm (_placement_panel)."""
    a = _placement_panel(ax, R, FIG3A_TREE, "panel_a", geom=geom, sb_at=sb_at)
    if not a["spec"]["np"]:
        _nonp_checks(R, a)


def panel_ed5a(ax, R, sb_at=None):
    """Extended Data Fig. 5A (NONP_3A only): the tree with the five NP ligases, drawn as Fig 3A was until the no-NP switch, reframed as
    the family test: are the NP ligases one clade in every run that has them, and does MetRS-L ever fall inside it?"""
    a = _placement_panel(ax, R, ED5A_TREE, "panel_ed5a", sb_at=sb_at)
    npf = fig3a_np_runs(a)
    R.num("a", "np_family_test", npf)
    r0 = npf["runs"][a["spec"]["run"]]
    R.check("a", "the NP-ligase clade support in the drawn tree equals the run's tree file", f"{D.PATHS['placement_run_trees']}/{a['spec']['run']}.treefile",
            f"drawn {npf['drawn_tree']['support_UF_SH']}; run {r0['support_UF_SH']}", npf["drawn_tree"]["support_UF_SH"] == r0["support_UF_SH"])
    R.check("a", "the five PyrN-family NP ligases form their own clade in all runs, and MetRS-L never falls inside it ",
            _run_tables_where(),
            f"{npf['n']} NP ligases ({', '.join(npf['labels'])}): one clade in {npf['n_clade']}/{npf['n_runs']} runs that have them "
            f"(UFBoot/SH-aLRT {npf['support_range'][0]} to {npf['support_range'][-1]}); MetRS-L inside in {npf['n_metrsl_inside']}; "
            f"{len(npf['runs_without_np'])} runs without them", npf["n"] == 5 and npf["n_clade"] == npf["n_runs"] and npf["n_metrsl_inside"] == 0)


ED5B_SETS = {      # run table taxon_set -> row label (ED5B; two lines where the set has two or more rows), in row order; T2 rows say 'T2, ...'
    "all taxa; 11 outgroups": "all taxa", "no NP ligases; 11 outgroups": "no NP ligases", "no outgroups (unrooted)": "no outgroups",
    "no NP ligases, no outgroups (unrooted)": "no NP ligases,\nno outgroups", "CysRS outgroup only": "CysRS\noutgroup only",
    "IleRS outgroup only": "IleRS\noutgroup only", "LeuRS outgroup only": "LeuRS\noutgroup only", "ValRS outgroup only": "ValRS\noutgroup only",
    "MetRS-L KASSS-type only": "KASSS-type\nMetRS-L only", "MetRS-L KMSKS-type only": "KMSKS-type\nMetRS-L only",
    "slowest half of MetRS-L": "slowest half\nof MetRS-L", "fastest 10% canonical removed": "fastest 10% of\nMetRS removed"}
ED5B_MODELS = {"LG+G4": "LG", "LG+C20+F+G (PMSF)": "C20", "LG+C60+F+G (PMSF)": "C60", "Q.PFAM+R10 (ModelFinder BIC)": "MF"}


def _split_label(fn, members):
    """Label ('SH-aLRT/UFBoot', as IQ-TREE wrote it) of the split `members` | rest in the tree file fn; None if it is not a split."""
    allc, ref, lab = _run_splits(fn)
    m = frozenset(members)
    return lab.get(m if ref not in m else allc - m)


_RUN_SPLITS = {}


def _run_splits(fn):
    """(leaves, reference leaf, {side without the reference leaf: node label}) of an IQ-TREE tree file (read once)."""
    if fn not in _RUN_SPLITS:
        t = Phylo.read(fn, "newick")
        ls = _leafsets(t)
        allc = ls[id(t.root)]; ref = min(allc)
        _RUN_SPLITS[fn] = (allc, ref, {(ls[id(c)] if ref not in ls[id(c)] else allc - ls[id(c)]): c.name or ""
                                       for c in t.find_clades() if c is not t.root and not c.is_terminal()})
    return _RUN_SPLITS[fn]


def _uf_sh(lab):
    """'SH-aLRT/UFBoot' (IQ-TREE) -> 'UFBoot/SH-aLRT' (the figure's order)."""
    v = lab.split("/")
    if len(v) != 2:
        raise ValueError(f"tree label {lab!r} is not SH-aLRT/UFBoot")
    return f"{v[1]}/{v[0]}"


def _sister_code(desc):
    """Short ED5B name of an immediate-sister description (describe_sister formats); raises on an unknown one."""
    m = re.fullmatch(r"archaeo-eukaryotic MetRS2 group \((\d+): .*\)", desc)
    if m:
        return "AE MetRS2"
    m = re.fullmatch(r"MetRS2 of (.+) \((MAGs?)\)", desc)
    if m:
        k = len(m.group(1).split(" + "))
        return f"{k} MAG{'s' if k > 1 else ''}"
    if re.fullmatch(r"NP ligases \(\d+\)", desc):
        return desc
    if re.fullmatch(r"all MetRS2 \+ NP ligases \(\d+ \+ \d+\)", desc):
        return "all MetRS2 + NP"
    if re.fullmatch(r"all MetRS2 \(\d+\)", desc):
        return "all MetRS2"
    try:
        js = json.loads(desc)
    except ValueError:
        js = None
    if isinstance(js, dict):
        return ", ".join(f"{v} {k}" for k, v in js.items())
    raise ValueError(f"ED5B: no short name for the immediate sister {desc!r}")


def ed5b_rows():
    """One row per run of fig3a_runs() (the runs + the no-NP control runs), ordered alignment / taxon set / model, with MetRS-L's split read
    from the run's tree file (must equal the table's MetRSL_monophyly_UF_SH) and the table's other columns."""
    runs = fig3a_runs()
    unknown = sorted(set(runs.taxon_set) - set(ED5B_SETS)) + sorted(set(runs.model) - set(ED5B_MODELS))
    if unknown:
        raise ValueError(f"ED5B: no row label for {unknown}")
    order = {k: i for i, k in enumerate(ED5B_SETS)}
    mo = {k: i for i, k in enumerate(ED5B_MODELS)}
    rows = []
    for run, r in runs.iterrows():
        fn = f"{r.trees}/{run}.treefile"
        allc = _run_splits(fn)[0]
        lab = _split_label(fn, [n for n in allc if n.startswith("MRSL")])
        mono = _uf_sh(lab) if lab is not None else None
        if mono != r.MetRSL_monophyly_UF_SH:
            raise ValueError(f"ED5B {run}: MetRS-L split {mono} in {fn} vs {r.MetRSL_monophyly_UF_SH} in the {r.table} table")
        has_np = any(n.startswith("NP_") for n in allc)
        m2 = r.MetRS2_MetRSL_NP_clade_UF_SH if has_np else r.MetRS2_MetRSL_clade_UF_SH
        if not has_np and r.MetRS2_MetRSL_NP_clade_UF_SH != "n/a (no NP ligases)":
            raise ValueError(f"ED5B {run}: no NP ligases in the tree, but MetRS2_MetRSL_NP_clade_UF_SH = {r.MetRS2_MetRSL_NP_clade_UF_SH!r}")
        unrooted = str(r.placement) == "n/a (unrooted)"
        if unrooted != ("unrooted" in r.taxon_set) or unrooted == any(n.startswith("OUT_") for n in allc):
            raise ValueError(f"ED5B {run}: placement {r.placement!r}, taxon set {r.taxon_set!r} and outgroup leaves disagree")
        if str(r.MetRS1_plus_MetRSL_clade) not in ("True", "False"):
            raise ValueError(f"ED5B {run}: MetRS1_plus_MetRSL_clade {r.MetRS1_plus_MetRSL_clade!r}")
        t2 = r.alignment.startswith("T2")
        rows.append(dict(run=run, table=r.table, alignment=r.alignment, taxon_set=r.taxon_set, model=r.model, n_taxa=int(r.n_taxa),
                         np_ligases=has_np, unrooted=unrooted, set_label=("T2, " if t2 else "") + ED5B_SETS[r.taxon_set],
                         model_label=ED5B_MODELS[r.model], metrsl=mono, metrs2=None if m2 == "not a clade" else m2,
                         metrs1=None if unrooted else r.MetRS1_plus_MetRSL_clade == "True", sister_support=r.MetRSL_plus_sister_UF_SH,
                         sister=r.immediate_sister, sister_label=_sister_code(r.immediate_sister), placement=r.placement,
                         metrs1_table=str(r.MetRS1_plus_MetRSL_clade) == "True", ufboot=iqtree_log(r.trees, run),
                         key=(t2, order[r.taxon_set], mo[r.model])))
    rows.sort(key=lambda d: d["key"])
    for d in rows:
        del d["key"]
    return rows


def panel_ed5b(ax, R):
    """Extended Data Fig. 5B: per-run robustness of the MetRS-L placement, one row per run (the runs and the no-NP
    control runs): MetRS-L monophyly, grouping with MetRS2 (+ the NP ligases where present), grouping with MetRS1, MetRS-L + its
    immediate sister. Circles: filled = UFBoot >= 95 and SH-aLRT >= 80, open = weaker (as in the trees). Grey bands: the drawn trees.
    PENDING (labelled placeholder) until the robustness_noNP.tsv exists."""
    if not os.path.exists(D.PATHS["placement_noNP_runs"]):
        placeholder(ax, "Per-run robustness of the MetRS-L placement", "the runs + the no-NP control: MetRS-L monophyly, grouping with "
                    "MetRS2, grouping with MetRS1, immediate sister", "robustness_table.tsv + placement_noNP/robustness_noNP.tsv")
        R.src("b", [D.PATHS["placement_runs"], "(pending: " + D.PATHS["placement_noNP_runs"] + ")"], "PENDING: per-run table (waits for "
              "the robustness_noNP.tsv)", S + ":panel_ed5b")
        R.num("b", "status", "pending")
        return
    rows = ed5b_rows()
    R.src("b", [D.PATHS[k] for _, k, _ in RUN_TABLES[:2 if NONP_3A else 1]], "run tables: taxon_set, model, MetRSL_monophyly_UF_SH, "
          "MetRS2_MetRSL(_NP)_clade_UF_SH, MetRS1_plus_MetRSL_clade, MetRSL_plus_sister_UF_SH, immediate_sister, placement", S + ":panel_ed5b")
    R.src("b", sorted({f"{D.PATHS[kt]}" for _, _, kt in RUN_TABLES[:2 if NONP_3A else 1]}), "<run>.treefile per table row (IQ-TREE, SH-aLRT/UFBoot): "
          "MetRS-L split, must equal MetRSL_monophyly_UF_SH", S + ":panel_ed5b")
    drawn = {FIG3A_TREES[FIG3A_TREE]["run"]: "Fig. 3A", FIG3A_TREES[ED5A_TREE]["run"]: "A"}
    R.num("b", "status", "drawn")
    R.num("b", "rows", rows)
    R.num("b", "drawn_rows", drawn)
    R.num("b", "sister_names", {k: sorted({d["sister"] for d in rows if d["sister_label"] == k}) for k in dict.fromkeys(d["sister_label"] for d in rows)})
    R.num("b", "model_names", {d["model_label"]: d["model"] for d in rows})
    R.num("b", "alignments", sorted({d["alignment"] for d in rows}))
    # UFBoot convergence (IQ-TREE's warning in each run's log). The unconverged runs have no -nm (IQ-TREE's default limit) and stop one
    # iteration past it; a run with -nm (the converged Fig 3A rerun, -nm 5000) must have converged, else the legend's 'default limit' is wrong
    logs = [d["ufboot"] for d in rows]
    R.src("b", sorted({os.path.dirname(u["log"]) for u in logs}), "<run>.log per table row (IQ-TREE): 'WARNING: bootstrap analysis did not "
          "converge', 'TREE SEARCH COMPLETED AFTER n ITERATIONS', -B / -nm in the command (last analysis in the log)", S + ":panel_ed5b")
    nc = [d for d in rows if not d["ufboot"]["converged"]]
    lim = sorted({d["ufboot"]["iterations"] - 1 for d in nc})
    reps = sorted({u["ufboot_replicates"] for u in logs}, key=str)
    if len(lim) > 1 or any(d["ufboot"]["nm"] is not None for d in nc) or len(reps) != 1 or reps[0] is None:
        raise ValueError(f"ED5B: UFBoot runs differ in -B ({reps}), stop at different iterations ({lim}) or an unconverged run has -nm")
    nm_runs = {d["run"]: dict(nm=d["ufboot"]["nm"], iterations=d["ufboot"]["iterations"]) for d in rows if d["ufboot"]["nm"] is not None}
    R.num("b", "ufboot_not_converged", dict(n=len(nc), n_runs=len(rows), runs=[d["run"] for d in nc], iteration_limit=lim[0] if lim else None,
                                            replicates=reps[0], converged_runs=[d["run"] for d in rows if d["ufboot"]["converged"]],
                                            nm_runs=nm_runs))
    # the superseded first runs (SUPERSEDED_RUNS; the no-NP C60 run before its -nm 5000 rerun): what the unconverged search had found
    sup_ = {run: superseded_run(run) for run in SUPERSEDED_RUNS if NONP_3A and run in {d["run"] for d in rows}}
    for run, s in sup_.items():
        R.src("b", s["files"], f"superseded first run of {run} (IQ-TREE log, report, tree file): UFBoot status, logL, MetRS-L's immediate sister",
              S + ":panel_ed5b")
        R.src("b", f"{fig3a_runs().trees[run]}/{run}.iqtree", f"current {run} report: logL (must equal the run table's)", S + ":panel_ed5b")
    R.num("b", "superseded", sup_)
    blank_ax(ax)
    W, H = ax_mm(ax)
    ax.set_xlim(0, W); ax.set_ylim(H, 0)
    pitch, top, gap = 2.75, 7.4, 1.4                         # row pitch, header depth, column gap (mm)
    if top + pitch * len(rows) > H:
        raise ValueError(f"ED5B: {len(rows)} rows need {top + pitch * len(rows):.1f} mm, the panel has {H:.1f}")
    cell = lambda s_: s_ if s_ is not None else "–"
    yn = {True: "Yes", False: "No", None: "n/a"}
    txtw = lambda s_: max(text_mm(x, FS_TINY) for x in s_.split("\n"))
    groups = []                                              # (first row, last row, label) per alignment / taxon set
    for i, d in enumerate(rows):
        if groups and (rows[groups[-1][0]]["alignment"], rows[groups[-1][0]]["taxon_set"]) == (d["alignment"], d["taxon_set"]):
            groups[-1][1] = i
        else:
            groups.append([i, i, cap1(d["set_label"])])       # display only (sentence case,)
    for g_ in groups:
        if g_[1] == g_[0]:
            g_[2] = g_[2].replace("\n", " ")                  # a one-row set: one line
    sup_w = 2.2 + max(txtw(cell(d[k])) for d in rows for k in ("metrsl", "metrs2", "sister_support"))
    cols = [("set_label", ("Taxon set", ""), max(txtw(g_[2]) for g_ in groups)), ("model_label", ("Model", ""), max(txtw(d["model_label"]) for d in rows)),
            ("metrsl", ("MetRS-L", "clade"), sup_w), ("metrs2", ("+ MetRS2", "(+ NP)"), sup_w), ("metrs1", ("+ MetRS1", ""), max(txtw(yn[d["metrs1"]]) for d in rows)),
            ("sister_support", ("+ immediate sister", ""), sup_w), ("sister_label", ("", ""), max(txtw(cap1(d["sister_label"])) for d in rows))]
    width = {k: max(w_, txtw(h_[0]), txtw(h_[1])) for k, h_, w_ in cols}
    width["sister_support"] = sup_w                            # its header runs on over the sister names
    gap = min(gap, (W - 1.0 - sum(width.values())) / (len(cols) - 1))      # 1 mm margin; gaps shrink to fit, down to 0.8 mm
    need = sum(width.values()) + gap * (len(cols) - 1)
    if gap < 0.8:
        raise ValueError(f"ED5B: the table needs {need:.1f} mm, the panel is {W:.1f} mm wide; columns {dict((k, round(v, 1)) for k, v in width.items())}")
    xs, x_ = {}, 0.0
    for k, _, _ in cols:
        xs[k] = x_; x_ += width[k] + gap
    x_end = x_ - gap
    for k, (h1, h2), _ in cols:
        if h1 or h2:
            t_ = ax.text(xs[k], top - 1.0, f"{h1}\n{h2}" if h2 else h1, fontsize=FS_TINY, color=INK, ha="left", va="bottom", linespacing=1.05)
            if h1.startswith("+ "):
                t_.set_gid(CONT)                               # '+ immediate sister' continues 'MetRS-L clade'
    ax.plot([0, x_end], [top - 0.5] * 2, color=INK, lw=0.4, solid_capstyle="butt")
    dot = lambda x, y, s_: ax.scatter([x + 0.7], [y], s=7, facecolors=INK if _strong(s_) else "white", edgecolors=INK, lw=0.45, zorder=4,
                                      clip_on=False)
    ry = lambda i: top + pitch * (i + 0.5)
    for i, d in enumerate(rows):
        if d["run"] in drawn:                                  # grey band: a tree drawn in Fig 3A or in A
            ax.add_patch(Rectangle((xs["model_label"] - 0.6, ry(i) - pitch / 2), x_end - xs["model_label"] + 1.2, pitch, fc=FAINT, ec="none", zorder=0))
    for j, (i0_, i1_, lab_) in enumerate(groups):
        if j:
            ax.plot([0, x_end], [ry(i0_) - pitch / 2] * 2, color=AXIS, lw=0.25, solid_capstyle="butt")
        ax.text(xs["set_label"], (ry(i0_) + ry(min(i1_, i0_ + 1))) / 2, lab_, fontsize=FS_TINY, color=INK, ha="left", va="center", linespacing=1.0)
    for i, d in enumerate(rows):
        y = ry(i)
        ax.text(xs["model_label"], y, d["model_label"], fontsize=FS_TINY, color=INK, ha="left", va="center")
        for k in ("metrsl", "metrs2", "sister_support"):
            if d[k] is not None:
                dot(xs[k], y, d[k])
            ax.text(xs[k] + 2.2, y, cell(d[k]), fontsize=FS_TINY, color=INK, ha="left", va="center")
        ax.text(xs["metrs1"], y, yn[d["metrs1"]], fontsize=FS_TINY, color=INK, ha="left", va="center")
        ax.text(xs["sister_label"], y, cap1(d["sister_label"]), fontsize=FS_TINY, color=INK, ha="left", va="center")   # display only
    _texts_clear(ax, "ED5B per-run table", pad=0.05)
    n_tab = collections.Counter(d["table"] for d in rows)
    R.check("b", "ED5B rows = the 24 runs + the no-NP control runs and the T1_none.C60 ",
            _run_tables_where(), f"{len(rows)} rows: {dict(n_tab)}",
            n_tab.get("main") == 24 and "T1_none.C60" in {d["run"] for d in rows if d["table"] == "no-NP control"})
    W9 = "analysis notes"
    uf = sorted({d["metrsl"].split("/")[0] for d in rows if d["metrsl"]})
    R.check("b", "all 28 runs: MetRS-L one clade in 28/28, UFBoot 100 in all; MetRS1 + MetRS-L in 0/28 ", W9,
            f"{len(rows)} runs; MetRS-L a clade in {sum(d['metrsl'] is not None for d in rows)}, UFBoot values {uf}; MetRS1 + MetRS-L (table) in "
            f"{sum(d['metrs1_table'] for d in rows)}", len(rows) == 28 and all(d["metrsl"] for d in rows) and uf == ["100"]
            and not any(d["metrs1_table"] for d in rows))
    pl = collections.Counter(d["placement"] for d in rows)
    R.check("b", "28-run placements: nested within MetRS2 18, sister to MetRS2 5, other 2, plus 3 unrooted (re-read "
            "from the tables)", W9, json.dumps(dict(pl)),
            dict(pl) == {"nested within MetRS2": 18, "sister to MetRS2": 5, "other": 2, "n/a (unrooted)": 3})
    nn = {d["model_label"]: d for d in rows if not d["np_ligases"] and not d["unrooted"]}
    pair = "MetRS2 of " + " + ".join(PAIR_GENOMES) + " (MAGs)"
    want = {"LG": ("nested within MetRS2", "100/99.8", f"MetRS2 of {PAIR_GENOMES[0]} (MAG)", "70/20.4"),
            "C20": ("nested within MetRS2", "99/99.4", pair, "100/97"),
            "C60": ("sister to MetRS2", "100/100", "all MetRS2 (119)", "100/100")}
    R.check("b", "no-NP runs: LG nested within MetRS2 (MetRS2 + MetRS-L 100/99.8; sister Eisenbacteria alone 70/20.4), C20 nested (99/99.4; the "
            "pair 100/97), C60 (converged rerun) sister to all MetRS2 (100/100; 100/100)", W9,
            "; ".join(f"{m}: {d['placement']}, {d['metrs2']}, {d['sister']} {d['sister_support']}" for m, d in nn.items()),
            set(nn) == set(want) and all((d["placement"], d["metrs2"], d["sister"], d["sister_support"]) == want[m] for m, d in nn.items()))
    un = [d["run"] for d in nc]
    R.check("b", "UFBoot not converged in 20 of the 28 runs: the earlier 21 without T1_noNP.C60, rerun with -nm 5000 and converged "
            "", W9, f"{len(nc)} of {len(rows)} not converged; T1_noNP.C60 {'not ' if 'T1_noNP.C60' in un else ''}converged; "
            f"-nm set in {nm_runs}", len(nc) == 20 and len(rows) == 28 and "T1_noNP.C60" not in un and set(nm_runs) == {"T1_noNP.C60"}
            and nm_runs["T1_noNP.C60"]["nm"] == 5000)
    for run, s in sup_.items():
        w_ = s["sister"]
        R.check("b", f"{run}: the -nm 5000 rerun converged; the first, 1,000-iteration run (not converged) had found a slightly worse tree "
                "(ΔlogL 10.3) with MetRS-L nested within MetRS2 next to the MAG pair, 100/98.2 (README.txt)",
                f"{W9}; {os.path.dirname(s['dir'])}/README.txt",
                f"rerun: -nm {s['log_now']['nm']}, converged {s['log_now']['converged']}, {s['log_now']['iterations']} iterations, logL "
                f"{s['logL_now']}; first run: -nm {s['log']['nm']}, converged {s['log']['converged']}, {s['log']['iterations']} iterations, logL "
                f"{s['logL']}; ΔlogL {s['delta_logL']:.4f}; first run's sister {w_['genomes']} ({w_['support']}), {w_['placement']}; same command "
                f"apart from -nm/--prefix {s['same_command_but_nm_prefix']}",
                s["log_now"]["nm"] == 5000 and s["log_now"]["converged"] and not s["log"]["converged"] and s["log"]["nm"] is None
                and s["log"]["iterations"] - 1 == 1000 and round(s["delta_logL"], 1) == 10.3 and w_["placement"] == "nested within MetRS2"
                and tuple(w_["genomes"]) == tuple(sorted(PAIR_GENOMES)) and w_["mags"] and w_["support"] == "100/98.2"
                and s["same_command_but_nm_prefix"])


# ============================================================================ b. domain architecture
def panel_b(ax, R, show=None, disp=None):
    """Domain architectures to scale. show (2026-12-21 restructure): the row labels to draw (condensed Fig 3B; None = all, Fig S6);
    every row is computed and registered either way. disp: display labels for drawn rows (registry keys keep the row labels)."""
    seg = D.tsv("seg_annot")
    pf = pd.read_csv(f"{ST}/arch_pfam.tsv", sep="\t"); mo = pd.read_csv(f"{ST}/arch_motifs.tsv", sep="\t")
    seqs = _fasta(f"{ST}/arch_seqs.faa"); rp = pd.read_csv(f"{ST}/residue_pairs_tmalign.tsv", sep="\t")
    R.src("b", D.PATHS["seg_annot"], "structure-based D1-D4 / N- and C-extensions per MetRS-L and NP member (metrsl_segments.py)", S + ":panel_b")
    R.src("b", [f"{ST}/arch_pfam.tsv", f"{ST}/arch_motifs.tsv", f"{ST}/arch_seqs.faa"], "Pfam envelopes (pyhmmer, iE<=1e-3) and regex motifs; "
          "src/prep_domains.py", S + ":panel_b")
    R.src("b", f"{ST}/residue_pairs_tmalign.tsv", "E. coli MetRS D1-D4 = residues structurally aligned to L. parvula MetRS-L D1-D4 "
          "(TM-align; 1F4L auth numbering + 1 = UniProt P00959)", S + ":panel_b")
    rows = [("Ecoli_MetRS", "E. coli MetRS"), ("Lpar_MetRSL", "L. parvula MetRS-L"), ("Ralb_MetRSL", "R. albus MetRS-L"),
            ("Fvag_MetRSL", "F. vaginae MetRS-L"), ("Bfib_MetRSL", "B. fibrisolvens MetRS-L"),
            ([k for k in seqs if k.startswith("Erysip_MetRSL")][0], "Erysipelotrichaceae MetRS-L"), ("Bstol_MetRSL", "B. stolpii MetRS-L (KMSKS-type)"),
            ("NP_PyrN", "PyrN"), ("NP_ForJ", "ForJ"), ("NP_ThzN", "ThzN"), ("NP_NngM", "NngM"), ("NP_Spb40_MetRSlike", "Spb40 (MetRS-like)"),
            ("Ecoli_GlnRS", "E. coli GlnRS"), ("Tth_GluRS", "T. thermophilus GluRS")]
    segmap = {"D1_Rossmann_N": DOMAIN["D1_Rossmann_N"], "D2_insertion": DOMAIN["D2_insertion"], "D3_Rossmann_C_KMSKS": DOMAIN["D3_Rossmann_C_KMSKS"],
              "D4_Cterm": DOMAIN["D4_Cterm"]}
    h = 0.55
    out = {}
    import matplotlib.pyplot as plt
    sc_fig = new_figure(60); sc_ax = mm_axes(sc_fig, 5, 5, 50, 50)          # rows not drawn go to a scratch axes
    shown = [lab for _, lab in rows] if show is None else list(show)
    if set(shown) - {lab for _, lab in rows}:
        raise ValueError(f"Fig 3B: unknown rows {sorted(set(shown) - {lab for _, lab in rows})}")
    ypos = {lab: k for k, lab in enumerate(shown)}
    disp = {"Spb40 (MetRS-like)": "Spb40-like (MetRS-like)", **(disp or {})}     # XOW80570.1 is Spb40-like
    lpd = seg[seg.member == "Lpar_MetRSL"]
    for i_row, (key, lab) in enumerate(rows):
        a_ = ax if lab in ypos else sc_ax
        i = ypos.get(lab, i_row)
        L_ = len(seqs[key])
        a_.plot([1, L_], [i, i], color=INK2, lw=0.6, zorder=1, solid_capstyle="butt")
        boxes = []
        member = key if key in set(seg.member) else None
        if member:
            for r in seg[seg.member == member].itertuples():
                if r.segment in segmap:
                    boxes.append((r.start, r.end, segmap[r.segment], ""))
                elif r.segment == "N_extension" and key.startswith("NP_"):
                    boxes.append((r.start, r.end, PAL["dom_cupin"], "Cupin"))
                elif r.segment == "C_extension":
                    boxes.append((r.start, r.end, PAL["dom_pp"], "PP"))
                else:
                    boxes.append((r.start, r.end, LIGHT, ""))
        elif key == "Ecoli_MetRS":
            for r in lpd.itertuples():
                x = rp[(rp.metrsl_resnum >= r.start) & (rp.metrsl_resnum <= r.end)]
                boxes.append((int(x.ecoli_resnum.min()) + 1, int(x.ecoli_resnum.max()) + 1, segmap[r.segment], ""))
            ob = pf[(pf.protein == key) & (pf.pfam == "tRNA_bind")]
            for r in ob.itertuples():
                boxes.append((r.start, r.end, PAL["dom_ob"], "OB"))
        else:
            for r in pf[pf.protein == key].itertuples():
                c = {"tRNA-synt_1c": PAL["dom_glx_cat"], "tRNA-synt_1c_C": PAL["dom_glx_barrel"],
                     "Anticodon_2": PAL["dom_glx_anticodon"]}.get(r.pfam)          # non-aaRS-family parts: greys
                if c:
                    boxes.append((r.start, r.end, c, {"tRNA-synt_1c_C": "β-barrel"}.get(r.pfam, "")))
        for a, b, c, t_ in boxes:
            a_.add_patch(Rectangle((a, i - h / 2), b - a + 1, h, fc=c, ec="white", lw=0.3, zorder=2))
            if t_:
                a_.text((a + b) / 2, i, t_, ha="center", va="center", fontsize=FS_TINY, color=INK, zorder=3)   # light fills, black text
        m = mo[mo.protein == key]
        for r in m[m.motif == "CxxC"].itertuples():
            a_.plot([r.start, r.start], [i - h / 2 - 0.05, i + h / 2 + 0.12], color=INK, lw=0.6, zorder=4)
        km = m[m.motif == "KMSKS"]
        for r in km.itertuples():
            # dark text: the D3/D4 fills are light since the domains share the Fig 3c palette (white was unreadable on pink)
            a_.text(r.start, i, r.seq, ha="center", va="center", fontsize=FS_TINY, color=INK, zorder=4)
        out[lab] = dict(length=L_, n_CxxC=int((m.motif == "CxxC").sum()), KMSKS=km.seq.iloc[0] if len(km) else None,
                        HIGH=m[m.motif == "HIGH"].seq.iloc[0] if (m.motif == "HIGH").any() else None)
        a_.text(L_ + 8, i, f"{L_}", va="center", fontsize=FS_TINY, color=INK)
    R.num("b", "proteins", out)
    kass_cxxc = [out[l]["n_CxxC"] for k, l in rows[1:6]]
    R.check("b", "KASSS-type MetRS-L (L. parvula, R. albus, Erysipelotrichaceae) have no CxxC; B. stolpii one; NP ligases 2-4 (analysis notes)",
            "analysis notes", {l: out[l]["n_CxxC"] for _, l in rows}, out["L. parvula MetRS-L"]["n_CxxC"] == 0
            and out["R. albus MetRS-L"]["n_CxxC"] == 0 and out["Erysipelotrichaceae MetRS-L"]["n_CxxC"] == 0 and out["B. stolpii MetRS-L (KMSKS-type)"]["n_CxxC"] == 1,
            f"F. vaginae MetRS-L has {out['F. vaginae MetRS-L']['n_CxxC']} CxxC (regex)")
    if not re.fullmatch(r"KMSK[ST]", str(out["B. stolpii MetRS-L (KMSKS-type)"]["KMSKS"])):
        raise ValueError("B. stolpii MetRS-L is labelled KMSKS-type but its signature is not KMSK[ST]")
    plt.close(sc_fig)
    ax.set_yticks(range(len(shown))); ax.set_yticklabels([italic_species(disp.get(l_, l_)) for l_ in shown], fontsize=FS_TINY)
    for tl in ax.get_yticklabels():              # only the binomials are italic; protein names stay roman
        tl.set_math_fontfamily("custom")
    ax.set_ylim(len(shown) - 0.4, -0.6); ax.set_xlim(0, 830)          # the 800 tick label stays inside the page (audit S18)
    ax.set_xticks([0, 200, 400, 600, 800]); ax.set_xticklabels(["0", "200", "400", "600", "800"]); ax.set_xlabel("Residue", fontsize=FS_SMALL, labelpad=1); clean_ax(ax); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    grp = lambda l_: 0 if l_ == "E. coli MetRS" else (1 if "MetRS-L" in l_ else (2 if l_ in ("PyrN", "ForJ", "ThzN", "NngM", "Spb40 (MetRS-like)") else 3))
    for k in range(1, len(shown)):                       # rules between the groups: MetRS | MetRS-L | NP ligases | GlnRS, GluRS
        if grp(shown[k]) != grp(shown[k - 1]):
            ax.axhline(k - 0.5, color=AXIS, lw=0.4)
    hs = [Rectangle((0, 0), 1, 1, fc=DOMAIN[k]) for k in DOMAIN] + [Line2D([0], [0], color=INK, lw=0.8)]
    ax.legend(hs, [DOMAIN_LABEL[k] for k in DOMAIN] + ["CxxC (Zn knuckle)"],
              loc="lower left", fontsize=FS_TINY, ncol=3, bbox_to_anchor=(-32.0 / (ax.get_position().width * fig_mm(ax)[0]), 1.0),
              handlelength=0.8, columnspacing=0.8, borderaxespad=0.3)


# ============================================================================ c. D1 MetRS-L with tRNA^Met and Met placed by superposition
STD1 = f"{CACHE}/struct_d1"
EXPD = f"{DATA}/experiments"
D1_CONSTRUCT = {"catalytic": "P02–P04", "pocket": "P05–P08", "pocket_minor": "P10–P12", "anticodon": "P09"}


def _place_labels(ax, items, xlim, ylim, cw, ch, occ=None):
    """Label placement in data coordinates (A). For each anchor, candidate text boxes on rings around it are scored by how much
    drawn structure they cover (occ: function box -> covered fraction), and the least-covered box that stays inside the axes and
    overlaps no earlier label wins; ties go to the shorter leader line. Text gets a white halo; a thin leader line joins it to the
    anchor. items: (text, x, y, kw)."""
    from matplotlib import patheffects as pe
    boxes, leaders = [], []

    def crosses(p1, p2, q1, q2):
        o = lambda a, b, c: np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        return o(p1, p2, q1) != o(p1, p2, q2) and o(q1, q2, p1) != o(q1, q2, p2)

    dirs = [(1, 1), (-1, 1), (1, -1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1), (2, 1), (-2, 1), (2, -1), (-2, -1)]
    for text, x, y, kw in items:
        w = cw * max(len(re.sub(r"\$[^$]*\$", "xxx", t_)) for t_ in text.split("\n")); h = ch * (text.count("\n") + 1)
        best = None
        for rad in (6, 9, 12, 15, 19, 24, 30):
            for dx, dy in dirs:
                nrm = np.hypot(dx, dy); tx, ty = x + rad * dx / nrm, y + rad * dy / nrm
                bx0 = tx - (w if dx < 0 else (w / 2 if dx == 0 else 0)); by0 = ty - (h if dy < 0 else (h / 2 if dy == 0 else 0))
                b = (bx0, by0, bx0 + w, by0 + h)
                if b[0] < xlim[0] or b[2] > xlim[1] or b[1] < ylim[0] or b[3] > ylim[1]:
                    continue
                if any(not (b[2] < o[0] - 0.5 or b[0] > o[2] + 0.5 or b[3] < o[1] - 0.5 or b[1] > o[3] + 0.5) for o in boxes):
                    continue
                cov = occ(b) if occ else 0.0
                nx = sum(crosses((x, y), (tx, ty), a_, b_) for a_, b_ in leaders)
                key = (nx, cov > 0.45, rad, round(cov, 2))   # no crossings, then not mostly over structure, then short leader
                if best is None or key < best[0]:
                    best = (key, tx, ty, b, dx, dy)
        if best is None:
            raise ValueError(f"no free position for label {text!r}")
        _, tx, ty, b, dx, dy = best
        boxes.append(b); leaders.append(((x, y), (tx, ty)))
        ax.annotate(text, xy=(x, y), xytext=(tx, ty), textcoords="data", fontsize=FS_TINY, color=kw.get("color", INK),
                    ha="left" if dx > 0 else ("right" if dx < 0 else "center"), va="bottom" if dy > 0 else ("top" if dy < 0 else "center"),
                    fontweight=kw.get("weight", "normal"), linespacing=1.0, zorder=5,
                    path_effects=[pe.withStroke(linewidth=1.6, foreground="white")],
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.45, shrinkA=0.3, shrinkB=0.8,
                                    path_effects=[pe.withStroke(linewidth=1.3, foreground="white")]))


def panel_c(axes, R):
    axi, axk = axes
    fn = f"{STD1}/d1_summary.json"
    sm = json.load(open(fn))
    R.src("c", [fn, sm["render"]["png"]], "D1 MetRS-L AlphaFold3 model with tRNA^Met (2CSX) and L-Met (1F4L) placed by TM-align superposition; "
          "clashes, anticodon distances and the render frame from src/prep_d1.py", S + ":panel_c")
    R.src("c", sm["model"], "AlphaFold3 model of B. fibrisolvens DSM 3071 MetRS-L (WP_242951204.1), full MSA (UniRef90, MGnify, small BFD, UniProt), no templates, top-ranked sample; pLDDT in B-factors", "src/prep_d1.py")
    R.src("c", sm["metrics"], "AlphaFold3 metrics (pLDDT, pTM, ranking score)", "src/prep_d1.py")
    R.src("c", [f"{STD1}/2CSX.cif", f"{ST}/ecoli_1F4L_A.pdb", f"{ST}/ecoli_1F4L_Met.pdb"], "RCSB entries 2CSX (A. aeolicus MetRS-tRNA^Met) and 1F4L "
          "(E. coli MetRS-Met) used only as superposition templates", "src/prep_d1.py")
    R.src("c", D.PATHS["seg_annot"], "domain bounds of Bfib_MetRSL (structure-based segmentation, as in 3b)", "src/prep_d1.py")
    # draft text (interim): predicted Cys3His site in the D2 (CP) domain. Geometry from the same D1 model; conservation over the
    # 307 representatives (the construct set's table on the reps_ref.aln; subtype by K[AS]SS / KMSK[ST] regex)
    from Bio.PDB import PDBParser
    ch_ = [c_ for c_ in PDBParser(QUIET=True).get_structure("d1", sm["model"])[0]][0]
    cys, his = (167, 172, 182), 186
    if [ch_[n].get_resname() for n in cys + (his,)] != ["CYS", "CYS", "CYS", "HIS"]:
        raise ValueError("D1 model: expected C167, C172, C182, H186")
    sgd = [float(np.linalg.norm(ch_[a]["SG"].coord - ch_[b]["SG"].coord)) for a, b in ((167, 172), (167, 182), (172, 182))]
    nd1 = min(float(np.linalg.norm(ch_[his]["ND1"].coord - ch_[n]["SG"].coord)) for n in cys)
    cv = pd.read_csv(D.PATHS["conservation_sites"], sep="\t").set_index("bfib_pos")
    R.src("c", D.PATHS["conservation_sites"], "conservation of D1 C167/C172/C182/H186 in KASSS-type and KMSKS-type representatives "
          "(experiments/src/conservation.py; reference columns with public protein ids)", S + ":panel_c")
    def kept(n, sub):
        n_ = int(cv.loc[n, f"{sub}_n"]); top = dict(x.split(":") for x in str(cv.loc[n, f"{sub}_top"]).split(","))
        return [int(top.get(cv.loc[n, "bfib_aa"], 0)), n_]
    R.num("c", "cys3his", dict(SG_SG_A=[round(min(sgd), 2), round(max(sgd), 2)], H186_ND1_to_SG_A=round(nd1, 2),
                               pLDDT=[round(float(ch_[n]["CA"].get_bfactor()), 1) for n in cys + (his,)],
                               KASSS={f"{cv.loc[n, 'bfib_aa']}{n}": kept(n, "KASSS") for n in cys + (his,)},
                               KMSKS={f"{cv.loc[n, 'bfib_aa']}{n}": kept(n, "KMSKS") for n in cys + (his,)}))
    img = plt.imread(sm["render"]["png"])       # RGBA, transparent background (neighbouring panels' text stays visible)
    x0, x1, y0, y1 = sm["render"]["extent"]
    axi.imshow(img, extent=[x0, x1, y0, y1], interpolation="lanczos", zorder=1)
    drawn = (img[..., 3] > 0.5) if img.shape[2] == 4 else (img.min(axis=2) < 0.93)   # structure pixels
    Hp, Wp = drawn.shape

    def occ(b):
        c0 = int(np.clip((b[0] - x0) / (x1 - x0) * Wp, 0, Wp - 1)); c1 = int(np.clip((b[2] - x0) / (x1 - x0) * Wp, 0, Wp - 1))
        r0 = int(np.clip((y1 - b[3]) / (y1 - y0) * Hp, 0, Hp - 1)); r1 = int(np.clip((y1 - b[1]) / (y1 - y0) * Hp, 0, Hp - 1))
        sub = drawn[r0:r1 + 1, c0:c1 + 1]
        return float(sub.mean()) if sub.size else 0.0
    padx = 0.06 * (x1 - x0)
    axi.set_xlim(x0 - padx, x1 + padx); axi.set_ylim(y0, y1); axi.set_aspect("equal"); blank_ax(axi)
    an = sm["anchors"]
    # Angstrom per character at FS_TINY in this axes
    axi.apply_aspect(); bb = axi.get_window_extent(); fig = axi.figure       # the drawn (aspect-adjusted) box
    a_per_pt = (axi.get_xlim()[1] - axi.get_xlim()[0]) / (bb.width / fig.dpi * 72)
    cw, ch = 0.52 * FS_TINY * a_per_pt, 1.25 * FS_TINY * a_per_pt
    mid = lambda ks: (np.mean([an[k]["x"] for k in ks]), np.mean([an[k]["y"] for k in ks]))
    acb = [k for k, v in an.items() if v["group"] == "anticodon_base"]
    items = [("H31/H34\n(HIGH)", *mid(["H31", "H34"]), {}), ("K433\n(KASSS)", an["K433"]["x"], an["K433"]["y"], {}),
             ("N388/Y392", *mid(["N388", "Y392"]), {}), ("D65, W344, M23", *mid(["D65", "W344", "M23"]), {}),
             ("R506/D652", *mid(["R506", "D652"]), {}), ("Anticodon\n" + "".join(k[0] for k in acb) + f" {acb[0][1:]}–{acb[-1][1:]}", *mid(acb), {}),
             ("Met", an["Met"]["x"], an["Met"]["y"], {}), ("tRNA$^{\\mathrm{Met}}$ (2CSX)", an["tRNA"]["x"], an["tRNA"]["y"] + 18, {})]
    _place_labels(axi, items, axi.get_xlim(), axi.get_ylim(), cw, ch, occ)
    wi_ = axi.get_position(original=True).width * fig_mm(axi)[0]; hi_ = axi.get_position(original=True).height * fig_mm(axi)[1]
    axi.text(5.0 / wi_, 1.0 + 1.0 / hi_, wrap_mm(italic_taxa(r"B. fibrisolvens DSM 3071 (D1) MetRS-L (AlphaFold3) with tRNA$^{\mathrm{Met}}$ (2CSX) and Met "
             "(1F4L) placed by superposition"), wi_ - 5.0, FS_TITLE),
             transform=axi.transAxes, ha="left", va="bottom", fontsize=FS_TITLE, color=INK, linespacing=1.05)
    # key + numbers
    blank_ax(axk); axk.set_xlim(0, 1); axk.set_ylim(0, 1)
    import matte; KC = {k_: matte.desat(v_) for k_, v_ in D1VIEW.items()}      # key swatches match the matte render's desaturated colours
    y = 0.99; dy = 2.62 / (axk.get_position().height * fig_mm(axk)[1])          # one 6.5-pt line
    axk.text(0.0, y, "Domains (structure-based segmentation)", fontsize=FS_TINY, color=INK, va="top"); y -= dy
    for d in sm["domains"]:
        axk.add_patch(Rectangle((0.0, y - 0.035), 0.07, 0.035, fc=KC[d["segment"]], ec="none", transform=axk.transAxes))
        axk.text(0.09, y - 0.0175, f"{D1VIEW_SHORT[d['segment']]} {d['start']}–{d['end']}", fontsize=FS_TINY, color=INK, va="center"); y -= dy
    y -= 0.02
    axk.text(0.0, y, "Marked residues", fontsize=FS_TINY, color=INK, va="top"); y -= dy
    for g_, lab, col in (("catalytic", "Catalytic H31/H34 (HIGH), K433", KC["grp_catalytic"]), ("pocket", "Pocket N388/Y392", KC["grp_pocket"]),
                         ("pocket_minor", "Pocket D65, W344, M23", KC["grp_pocket_minor"]), ("anticodon", "Anticodon R506/D652", KC["grp_anticodon"])):
        axk.scatter([0.035], [y - 0.0175], s=14 if g_ != "pocket_minor" else 7, c=[col], lw=0, transform=axk.transAxes, clip_on=False)
        axk.text(0.1, y - 0.0175, lab, fontsize=FS_TINY, color=INK, va="center"); y -= dy
    y -= 0.02
    axk.plot([0.0, 0.07], [y - 0.0175] * 2, color=KC["tRNA"], lw=2.2, transform=axk.transAxes, solid_capstyle="butt")
    axk.text(0.1, y - 0.0175, "tRNA$^{\\mathrm{Met}}$ (2CSX), not tRNA$^{\\mathrm{Gln}}$", fontsize=FS_TINY, color=INK, va="center"); y -= dy
    axk.plot([0.0, 0.07], [y - 0.0175] * 2, color=KC["anticodon_bases"], lw=2.2, transform=axk.transAxes, solid_capstyle="butt")
    axk.text(0.1, y - 0.0175, "Anticodon bases 34–36", fontsize=FS_TINY, color=INK, va="center"); y -= dy
    axk.plot([0.0, 0.07], [y - 0.0175] * 2, color=KC["met"], lw=1.2, transform=axk.transAxes, solid_capstyle="butt")
    axk.text(0.1, y - 0.0175, "L-Met (1F4L)", fontsize=FS_TINY, color=INK, va="center"); y -= dy
    pl = sm["placements"]; ch_ = sm["chosen"]; ot = [k for k in pl if k != ch_][0]
    nm = {"global": "global", "D4": "D4-anchored"}
    stats = (f"model pLDDT {sm['mean_plddt_bfactor']:.1f}, pTM {sm['ptm']:.2f}\n"
             f"tRNA: {nm[ch_]} fit, TM {pl[ch_]['tm_query']:.2f}/{pl[ch_]['tm_ref']:.2f},\n"
             f"RMSD {pl[ch_]['rmsd']:.1f} Å; {pl[ch_]['clash_pairs_2p5A']} clash pairs\n"
             f"< 2.5 Å ({nm[ot]}: {pl[ot]['clash_pairs_2p5A']})")
    # the model and placement statistics (pLDDT, pTM, TM-scores, RMSD, clash pairs) are in the legend
    # numbers + cross-checks
    R.num("c", "d1", dict(model_kind=sm["model_kind"], mean_plddt=sm["mean_plddt_bfactor"], ptm=sm["ptm"], n_res=sm["n_res"], domains=sm["domains"],
                          placements={k: {x: v[x] for x in ("tm_query", "tm_ref", "rmsd", "aligned", "clash_pairs_2p5A", "clash_nucleotides",
                                                             "clash_protein_residues", "anticodon_arm_clash_pairs", "anticodon_min_dist_R506_A",
                                                             "anticodon_min_dist_D652_A", "D4_residues_within_4p5A_of_34_36", "end_nt",
                                                             "end_nt_min_dist_HIGH_A", "clash_pairs_by_tRNA_region", "clash_pairs_by_domain")}
                                      for k, v in pl.items()},
                          chosen=ch_, choice_basis=sm["choice_basis"], ref_2CSX=sm["ref_2CSX"], met=sm["met_1F4L"], d1_to_ecoli=sm["d1_to_ecoli"],
                          view=sm.get("view")))
    afs_fn = f"{DATA}/analysis/structure_checks/af3_full_summary.json"
    afs = json.load(open(afs_fn))["D1MetRSL_AF3_fullMSA"]
    R.src("c", afs_fn, "cross-check of mean pLDDT (CA) / pTM of the AlphaFold3 full-MSA top sample", S + ":panel_c")
    R.check("c", f"D1 AlphaFold3 (full MSA) mean pLDDT {afs['mean_plddt_CA']}, pTM {afs['ptm']} (af3_full_summary.json)", afs_fn,
            f"{sm['mean_plddt_bfactor']:.2f} / {sm['ptm']}", abs(sm["mean_plddt_bfactor"] - float(afs["mean_plddt_CA"])) < 0.01
            and abs(sm["ptm"] - float(afs["ptm"])) < 0.005)
    want = {"H31": "H21", "H34": "H24", "K433": "K332", "N388": "I297", "Y392": "H301", "D65": "D52", "W344": "W253", "M23": "L13"}
    R.src("c", f"{EXPD}/constructs.tsv", "E. coli equivalents stated for the ordered mutants (cross-check of the structural alignment)", S + ":panel_c")
    R.check("c", "D1 -> E. coli MetRS equivalents of the marked residues equal those in experiments/constructs.tsv", f"{EXPD}/constructs.tsv",
            {k: sm["d1_to_ecoli"].get(k) for k in want}, all(sm["d1_to_ecoli"].get(k) == v for k, v in want.items()))
    # 2026-12-21: the experiments package's position_map.tsv distances are from the earlier ESMFold2 model; the AlphaFold3 values are
    # checked against the independent pocket comparison (same model file, same 1F4L superposition)
    pcf = f"{DATA}/analysis/structure_checks/pocket_compare.tsv"
    pc_ = pd.read_csv(pcf, sep="\t").set_index("model").loc["AF3 full seed-1_sample-1"]
    R.src("c", pcf, "cross-check: Y392 / N388 minimum heavy-atom distance to the carried-over Met, AF3 full-MSA top sample", S + ":panel_c")
    md = sm["met_1F4L"]["min_dist_all_atoms_A"]
    cmp_ = {"Y392": (md["Y392"], float(pc_["Y392_min_heavy_to_Met_A"])), "N388": (md["N388"], float(pc_["N388_min_heavy_to_Met_A"]))}
    R.check("c", "distances of N388 / Y392 to the placed Met equal the pocket comparison of the same AlphaFold3 model", pcf, cmp_,
            all(abs(a - b) < 0.02 for a, b in cmp_.values()))


# ============================================================================ c (2026-12-09). D1 model superposed on E. coli MetRS, Proto style
STOV = f"{CACHE}/struct_d1_overlay"


def domain_key(ax, x, y, keys=None, wmax=None, fs=None, three_d=False, extra=()):
    """The one domain key of Fig 3: swatch + label per domain from (x, y) mm (axes in mm, y down),
    wrapping to a new row (2.6 mm lower) past wmax mm. three_d: the deeper structure shades (DOMAIN_3D). extra: more (colour, label)
    entries after the domains (e.g. the PDB reference grey). Returns (right edge of the last entry, y of the last row)."""
    fs = fs or FS_TINY
    cols = DOMAIN_3D if three_d else DOMAIN
    x0 = x
    for c, lab in [(cols[k], DOMAIN_LABEL[k]) for k in (list(DOMAIN) if keys is None else keys)] + list(extra):
        w = 2.4 + text_mm(lab, fs)
        if wmax is not None and x > x0 and x + w > x0 + wmax:
            x, y = x0, y + 2.6
        ax.add_patch(Rectangle((x, y - 0.9), 1.8, 1.8, fc=c, ec="none"))
        ax.text(x + 2.4, y, lab, ha="left", va="center", fontsize=fs, color=INK, math_fontfamily="custom")
        x += w + 2.2
    return x, y


MET_BAND = 10.4          # mm under the structure for the pLDDT/RMSD block when metrics_below


def panel_c_overlay(ax, R, key=True, metrics_below=False, metrics_header=False):
    """The D1
    MetRS-L model (AlphaFold3 full MSA since 2026-12-21; ESMFold2 before) coloured by domain, superposed on PDB 1F4L (E. coli MetRS) in light grey (src/prep_d1_overlay.py:
    TM-align matrix of prep_d1, re-run and checked). No tRNA, Met, residue labels or construct key (those are in Extended Data).
    key=False: the domain key is drawn once for the figure (with 3B)."""
    fn = f"{STOV}/summary.json"
    sm = json.load(open(fn))
    d1 = json.load(open(f"{STD1}/d1_summary.json"))
    R.src("c", [fn, sm["render"]["png"], f"{STOV}/tm_check_1F4L.txt"], "D1 model superposed on 1F4L chain A by the TM-align matrix of "
          "src/prep_d1.py (re-run and checked equal); PyMOL render, model by domain, 1F4L grey; src/prep_d1_overlay.py", S + ":panel_c_overlay")
    R.src("c", sm["model"], "AlphaFold3 model of B. fibrisolvens DSM 3071 MetRS-L (WP_242951204.1), full MSA (UniRef90, MGnify, small BFD, UniProt), no templates, top-ranked sample; pLDDT in B-factors",
          "src/prep_d1.py")
    R.src("c", f"{ST}/ecoli_1F4L_A.pdb", "RCSB entry 1F4L chain A (E. coli MetRS), the superposition reference", "src/prep_d1.py")
    m1 = d1["met_1F4L"]
    same = (abs(sm["tm_query"] - m1["tm_query"]) < 1e-4 and abs(sm["tm_ref"] - m1["tm_ref"]) < 1e-4 and abs(sm["rmsd"] - m1["rmsd"]) < 1e-3
            and sm["aligned"] == m1["aligned"] and abs(sm["mean_plddt"] - d1["mean_plddt_bfactor"]) < 1e-3 and sm["ptm"] == d1["ptm"])
    R.check("c", "overlay numbers equal the D1 summary (prep_d1: TM-align to 1F4L; AlphaFold3 pLDDT/pTM)", f"{STD1}/d1_summary.json",
            dict(overlay=[sm["tm_query"], sm["tm_ref"], sm["rmsd"], sm["aligned"], sm["mean_plddt"], sm["ptm"]],
                 d1=[m1["tm_query"], m1["tm_ref"], m1["rmsd"], m1["aligned"], d1["mean_plddt_bfactor"], d1["ptm"]]), same)
    R.check("c", "CA RMSD over the TM-align pairs after the transform reproduces TM-align's RMSD (prep_d1_overlay)", f"{STOV}/summary.json",
            f"{sm['rmsd_check_ca']} vs {sm['rmsd']}", abs(sm["rmsd_check_ca"] - sm["rmsd"]) <= 0.05)
    R.num("c", "overlay", dict(mean_plddt=sm["mean_plddt"], ptm=sm["ptm"], n_res=sm["n_res"], reference="PDB 1F4L chain A (E. coli MetRS)",
                               tm_query=sm["tm_query"], tm_ref=sm["tm_ref"], rmsd=sm["rmsd"], aligned=sm["aligned"], domains=sm["domains"],
                               view=sm["view"]))
    W, Hh = ax_mm(ax)
    blank_ax(ax); ax.set_xlim(0, W); ax.set_ylim(Hh, 0)
    img = _crop(plt.imread(sm["render"]["png"]), pad=4)
    ih, iw = img.shape[:2]
    top = 7.0 + (2.6 if key else 0.0)                       # title + key band (mm)
    hh = Hh - top - (MET_BAND if metrics_below else 0.0)    # metrics_below (2026-12-21): the pLDDT/RMSD block under the structure
    # metrics_header (2026-12-21, packing): pLDDT and RMSD on the key line of the header, the structure takes the rest of the box
    ww = min(W, hh * iw / ih)
    hh = ww * ih / iw
    ax.text(0, 0.2, italic_taxa("B. fibrisolvens MetRS-L, AlphaFold3 model"), ha="left", va="top", fontsize=FS_TITLE, color=INK,
            math_fontfamily="custom")
    ref = [(PAL["ref_3d"], italic_taxa("PDB 1F4L (E. coli MetRS)"))]
    if key:
        xk_, yk = domain_key(ax, 0, 4.3, three_d=True, wmax=W, extra=ref)
    else:
        xk_, yk = domain_key(ax, 0, 4.3, keys=[], extra=ref)
    if metrics_header:
        mt_ = f"pLDDT {r1(sm['mean_plddt'])}; RMSD {sm['rmsd']:.1f} Å over {sm['aligned']} residues"
        if xk_ + text_mm(mt_, FS_TINY) > W + 0.3:
            raise ValueError(f"3C: the header metrics ({text_mm(mt_, FS_TINY):.1f} mm) do not fit after the key at {xk_:.1f} mm in {W:.1f} mm")
        ax.text(xk_, 4.3, mt_, ha="left", va="center", fontsize=FS_TINY, color=INK)
        x0 = (W - ww) / 2
        ax.imshow(img, extent=(x0, x0 + ww, top + hh, top), interpolation="lanczos", zorder=1)
        ax.set_xlim(0, W); ax.set_ylim(Hh, 0)
        return
    # metrics block: the first corner of the free area (title/key band excluded) whose text box clears every structure pixel
    # (alpha > 0.01, 0.8 mm margin); raises if none is clear (the 2026-12-09 prototype had the block over the D2 domain)
    lines = [(f"pLDDT {r1(sm['mean_plddt'])}", FS, 3.4), (f"RMSD {sm['rmsd']:.1f} Å to PDB 1F4L", FS, 3.2),
             (italic_taxa(f"(E. coli MetRS; {sm['aligned']} aligned residues)"), FS_TINY, 2.8)]
    bw_ = max(text_mm(t_, f_) for t_, f_, _ in lines) + 0.4          # mathtext measured as drawn (Arial custom fontset)
    bh_ = sum(h_ for _, _, h_ in lines)
    occ = img[:, :, 3] > 0.01 if img.shape[2] == 4 else img[:, :, :3].min(axis=2) < 0.97

    def clear(x0, xa, ya):
        px0, px1 = int((xa - 0.8 - x0) / ww * iw), int(np.ceil((xa + bw_ + 0.8 - x0) / ww * iw))
        py0, py1 = int((ya - 0.8 - top) / hh * ih), int(np.ceil((ya + bh_ + 0.8 - top) / hh * ih))
        return not occ[max(py0, 0):max(py1, 0), max(px0, 0):max(px1, 0)].any()
    corners = [("top-left", 0.0, top + 0.6), ("top-right", W - bw_, top + 0.6), ("bottom-right", W - bw_, Hh - bh_),
               ("bottom-left", 0.0, Hh - bh_)]
    # the structure keeps its full size; it is right-aligned, centred or left-aligned in the box, whichever first leaves a clear corner
    if metrics_below:                                       # structure centred under the header, the block left-aligned with it below
        corners = [("below", (W - ww) / 2, top + hh + 1.0)]          # 1 mm under the image (the clearance check keeps 0.8 mm)
        if top + hh + 1.0 + bh_ > Hh + 1e-6:
            raise ValueError(f"3C: the pLDDT/RMSD block does not fit under the structure ({top + hh + 1.0 + bh_:.1f} > {Hh:.1f} mm)")
    pick = next(((x0, nm, xa, ya) for x0 in (((W - ww) / 2,) if metrics_below else (W - ww, (W - ww) / 2, 0.0))
                 for nm, xa, ya in corners if clear(x0, xa, ya)), None)
    if pick is None:
        raise ValueError(f"3C: the pLDDT/RMSD block ({bw_:.1f} x {bh_:.1f} mm) overlaps the structure in every corner")
    x0, _, xa, ya = pick
    ax.imshow(img, extent=(x0, x0 + ww, top + hh, top), interpolation="lanczos", zorder=1)
    ax.set_xlim(0, W); ax.set_ylim(Hh, 0)
    for t_, f_, h_ in lines:
        ax.text(xa, ya, t_, ha="left", va="top", fontsize=f_, color=INK, math_fontfamily="custom")
        ya += h_


# ============================================================================ pocket zoom (Fig 3D since 2026-12-18)
STPK = f"{CACHE}/struct_pocket"
POCKET_COLS = [12, 13, 14, 15, 52, 253, 256, 257, 260, 297, 301]     # the E. coli positions of the pocket table (Fig 3F)
# label placement (mm from the side-chain centroid of the residue on the drawn image; ha, va), chosen on the render
# (anchor, text, (dx, dy) mm, ha, va, leader): leader = thin line from the top of the text towards the side chain. The carried-over Met
# of the model view is not labelled (its own Met23 side chain sits where the label would go); the legend names it.
POCKET_LABELS = {"metrs": [("ecoli_297", "Ile297", (-1.0, 6.2), "center", "top", True), ("ecoli_301", "His301", (4.6, 1.6), "left", "center", False),
                           ("met_centroid", "Met", (-1.5, -4.2), "center", "bottom", False)],
                 "metrsl": [("d1_388", "Asn388", (-1.0, 6.2), "center", "top", True), ("d1_392", "Tyr392", (5.2, 1.6), "left", "center", False)]}


def panel_pocket(axes, R):
    """The Met pocket of E. coli MetRS (crystal,
    PDB 1F4L chain A, with its L-Met) and the same region of the D1 MetRS-L model (AlphaFold3 since 2026-12-21), one camera (src/prep_pocket.py: 1F4L into
    the model frame by prep_d1's TM-align matrix, re-run and checked). Sticks: the crystal contacts of the Met (<= 4.5 A) and their
    structurally aligned D1 residues; dark: the pair of the pocket table's box (E. coli I297/H301 = D1 N388/Y392). The Met on the
    model is the crystal Met carried over by the superposition (translucent), not a modelled ligand. Labels: the pair and the Met."""
    axl, axr = axes
    fn = f"{STPK}/summary.json"
    sm = json.load(open(fn))
    R.src("d", [fn, sm["render"]["metrs"], sm["render"]["metrsl"], f"{STPK}/tm_check_1F4L.txt"], "1F4L chain A + its Met into the D1 "
          "model frame by the TM-align matrix of src/prep_d1.py (re-run and checked equal); crystal contacts of the Met <= 4.5 A mapped "
          "to D1 through TM-align's alignment; PyMOL renders with one camera; src/prep_pocket.py", S + ":panel_pocket")
    R.src("d", sm["model"], "AlphaFold3 model of B. fibrisolvens DSM 3071 MetRS-L (WP_242951204.1), full MSA (UniRef90, MGnify, small BFD, UniProt), no templates, top-ranked sample; pLDDT in B-factors",
          "src/prep_d1.py")
    R.src("d", f"{ST}/ecoli_1F4L_A.pdb", "RCSB entry 1F4L chain A (E. coli MetRS) and its L-Met (ecoli_1F4L_Met.pdb)", "src/prep_struct.py")
    pk = sm["pocket"]
    cols = [p_["ecoli"] for p_ in pk]
    R.check("d", "the crystal contacts of the Met (<= 4.5 A) are exactly the E. coli positions of the pocket table (Fig 3F)",
            fn, dict(contacts=cols, table=POCKET_COLS), cols == POCKET_COLS)
    if cols != POCKET_COLS:
        raise ValueError(f"3D: crystal contacts {cols} differ from the pocket-table positions {POCKET_COLS}")
    hl = sm["highlight"]
    pair = {e: f"{v['ecoli_aa']}{e} = D1 {v['d1_aa']}{v['d1']}" for e, v in hl.items()}
    okp = pair == {"297": "I297 = D1 N388", "301": "H301 = D1 Y392"}
    R.check("d", "highlighted pair = the boxed pair of the pocket table (I297N/H301Y; D1 N388/Y392, supplementary structure panel)", fn,
            pair, okp)
    if not okp:
        raise ValueError(f"3D: highlighted pair {pair}")
    plddt = [p_["d1_plddt"] for p_ in pk if p_["d1"]]
    R.num("d", "pocket", dict(contact_cutoff_A=sm["contact_cutoff_A"],
                              contacts=[dict(ecoli=f"{p_['ecoli_aa']}{p_['ecoli']}", d1=(f"{p_['d1_aa']}{p_['d1']}" if p_["d1"] else None),
                                             min_dist_met_A=p_["min_dist_met_A"], d1_plddt=p_["d1_plddt"]) for p_ in pk],
                              d1_plddt_min=min(plddt), d1_plddt_max=max(plddt), n_contacts=len(pk),
                              n_identical=sum(p_["ecoli_aa"] == p_["d1_aa"] for p_ in pk),
                              carried_met_min_dist_A=sm["min_dist_to_carried_met_A"], clip_front_A=sm["clip_front_A"]))
    x0, x1, y0, y1 = sm["render"]["extent_A"]
    for ax, key, title in ((axl, "metrs", "E. coli MetRS, crystal (PDB 1F4L)"), (axr, "metrsl", "MetRS-L, AlphaFold3 model")):
        W, Hh = ax_mm(ax)
        blank_ax(ax); ax.set_xlim(0, W); ax.set_ylim(Hh, 0)
        top = 4.2
        ww = W; hh = ww * (y1 - y0) / (x1 - x0)
        if top + hh > Hh + 1e-6:
            raise ValueError(f"3D: render ({ww:.1f} x {hh:.1f} mm) does not fit under the title in {W:.1f} x {Hh:.1f} mm")
        ax.imshow(plt.imread(sm["render"][key]), extent=(0, ww, top + hh, top), interpolation="lanczos", zorder=1)
        ax.set_xlim(0, W); ax.set_ylim(Hh, 0)
        ax.text(0, 0.2, italic_taxa(title), ha="left", va="top", fontsize=FS_SMALL, color=INK, math_fontfamily="custom")
        for anc, lab, (dx, dy), ha, va, leader in POCKET_LABELS[key]:
            v = sm["anchors"][anc]
            X = (v[0] - x0) / (x1 - x0) * ww; Y = top + (y1 - v[1]) / (y1 - y0) * hh
            ax.text(X + dx, Y + dy, lab, ha=ha, va=va, fontsize=FS_SMALL, color=INK, zorder=3)
            if leader:                                   # from 0.4 mm above the text to 1.4 mm short of the side-chain centroid
                (lx, ly), (tx, ty) = (X + dx, Y + dy - 0.4), (X, Y)
                d_ = np.hypot(tx - lx, ty - ly)
                ax.plot([lx, lx + (tx - lx) * (d_ - 1.4) / d_], [ly, ly + (ty - ly) * (d_ - 1.4) / d_], color=INK, lw=0.4, zorder=3,
                        solid_capstyle="butt")
        if key == "metrsl":
            R.num("d", "render", dict(width_mm=round(ww, 1), height_mm=round(hh, 1), extent_A=[round(x0, 2), round(x1, 2), round(y0, 2), round(y1, 2)]))


# ============================================================================ d. active-site pocket
def _ec_resnums():
    st = MMCIFParser(QUIET=True).get_structure("1F4L", f"{ST}/1F4L.cif")
    ch = [c for c in st[0] if sum(1 for r in c if r.id[0] == " ") > 300][0]
    res = [r for r in ch if r.id[0] == " "]
    return [r.id[1] for r in res], "".join(index_to_one(three_to_index(r.get_resname())) if r.get_resname() != "MSE" else "M" for r in res)


def _aln_columns(positions):
    aln = {k: v.upper() for k, v in _fasta(D.PATHS["reps_aln"]).items()}
    nums, seq = _ec_resnums()
    row = aln["REF_Ecoli_MetRS_1F4L"]
    if row.replace("-", "") != seq:
        raise ValueError("REF_Ecoli_MetRS_1F4L row does not match the 1F4L chain sequence")
    col, i = {}, 0
    for j, ch in enumerate(row):
        if ch != "-":
            col[nums[i]] = j; i += 1
    reps = {k: v for k, v in aln.items() if not k.startswith(("REF_", "Q_"))}
    return aln, reps, {p: col[p] for p in positions}, dict(zip(nums, seq))


# logo colours by chemistry, from the house palette (restyle 2026-12-08): hydrophobic ink, small/polar teal, N/Q brown, basic blue, acidic magenta
LOGO_COLORS = {**{a: PAL["logo_hydrophobic"] for a in "AVLIPWFM"}, **{a: PAL["logo_polar"] for a in "GSTYC"},
               **{a: PAL["logo_amide"] for a in "NQ"}, **{a: PAL["logo_basic"] for a in "KRH"},
               **{a: PAL["logo_acidic"] for a in "DE"}}      # chemistry classes


def _logo(ax, seqs, cols, positions, title, color_map=None, ecres=None, ylabel=True, xt=True, wrap=False):
    rows = []
    for p in positions:
        c = collections.Counter(s[cols[p]] for s in seqs.values())
        tot = sum(v for k, v in c.items() if k != "-")
        rows.append({a: c.get(a, 0) / tot for a in "ACDEFGHIKLMNPQRSTVWY"})
    df = pd.DataFrame(rows)
    logomaker.Logo(df, ax=ax, color_scheme=color_map or LOGO_COLORS, show_spines=False, font_name=FONT, vpad=0.05)
    ax.set_xticks(range(len(positions)))
    ax.set_xticklabels([f"{ecres[p]}{p}" if ecres else str(p) for p in positions] if xt else [], fontsize=FS_TINY, rotation=90)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["0", "1"], fontsize=FS_TINY); ax.set_ylim(0, 1)
    if ylabel:
        ax.set_ylabel("Frequency", fontsize=FS_SMALL, labelpad=1)
    ax.tick_params(length=1, pad=1)
    if wrap and title and text_mm(title, FS_TINY) > ax_mm(ax)[0] + 1.0:      # narrow logos (supplement, 2026-12-21): wrap the title
        title = wrap_mm(title, ax_mm(ax)[0], FS_TINY)
    ax.set_title(title, fontsize=FS_TINY, loc="left", pad=3.5, linespacing=1.05)
    return df


class _Route:
    """Registry proxy (2026-12-21 restructure): numbers in `keys` and sources whose files contain one of `files` go to `main`, the rest
    (and every check) to `junk`; used where a panel part is drawn in another figure than the rest of the panel."""

    def __init__(self, main, junk, keys=(), files=()):
        self.main, self.junk, self.keys, self.files = main, junk, set(keys), tuple(files)

    def src(self, panel, files, *a, **k):
        fl = [files] if isinstance(files, str) else list(files)
        (self.main if any(any(f_ in x for f_ in self.files) for x in fl) else self.junk).src(panel, files, *a, **k)

    def num(self, panel, key, value):
        return (self.main if key in self.keys else self.junk).num(panel, key, value)

    def check(self, panel, *a, **k):
        return self.junk.check(panel, *a, **k)


def panel_d(axes, R, logos="separate"):
    """Pocket table + logos. logos (2026-12-21 restructure): 'separate' = table, route-less logo, route-bearing logo (axes: table, two
    logos); 'combined' = table and ONE logo over all MetRS-L representatives (axes: table, logo; Fig 3E), the two route-status logos
    computed on a scratch page so their numbers still register."""
    import matplotlib.pyplot as plt
    if logos == "combined":
        axg, axc = axes
        sc_ = new_figure(80); axl1, axl2 = mm_axes(sc_, 10, 10, 50, 12), mm_axes(sc_, 10, 40, 50, 12)
    else:
        axg, axl1, axl2 = axes
    pk = D.tsv("pocket_np").set_index("protein")
    tm = pd.read_csv(f"{ST}/pocket_map_tmalign.tsv", sep="\t")
    R.src("d", D.PATHS["pocket_np"], "residues at E. coli MetRS (1F4L auth) Met-pocket positions; local MAFFT L-INS-i of 6 MetRS-L, 5 NP, 3 MetRS",
          S + ":panel_d")
    R.src("d", f"{ST}/pocket_map_tmalign.tsv", "independent structural mapping (TM-align of the L. parvula AF2 model on 1F4L)", S + ":panel_d")
    R.src("d", sorted(glob.glob(f"{D.PATHS['af2_dir']}/Lpar_MetRSL_unrelaxed_rank_001_*.pdb")),
          "L. parvula MetRS-L AF2/ColabFold rank-1 model behind pocket_map_tmalign.tsv (src/prep_struct.py)", "src/prep_struct.py")
    R.src("d", D.PATHS["reps_aln"], "MAFFT alignment of the MetRS-L representatives (70% id) + refs; columns at 1F4L positions; RL/RB from leaf names",
          S + ":panel_d")
    pos = [12, 13, 14, 15, 52, 253, 256, 257, 260, 297, 301]
    rows = [("EcMetRS_1F4L", "E. coli MetRS"), ("LparMetRS", "L. parvula MetRS"), ("Lpar_MetRSL", "L. parvula MetRS-L"),
            ("TMalign", "  Same, by structure"), ("Ralb_MetRSL", "R. albus"), ("Fvag_MetRSL", "F. vaginae"),
            ("Bfib_MetRSL", "B. fibrisolvens"), ("Erysip_MetRSL_GCA_017405785.1", "Erysipelotrichaceae"),
            ("Bstol_MetRSL", "B. stolpii (KMSKS)"), ("NP_PyrN", "PyrN"), ("NP_ForJ", "ForJ"), ("NP_ThzN", "ThzN"), ("NP_NngM", "NngM"),
            ("NP_Spb40_MetRSlike", "Spb40-like")]
    tmr = dict(zip(tm.ecoli_resnum, tm.metrsl_res))
    ec = pk.loc["EcMetRS_1F4L"]
    grid = []
    for k, lab in rows:
        vals = [tmr[p] for p in pos] if k == "TMalign" else [pk.loc[k, f"Ec{p}"] for p in pos]
        grid.append(vals)
    for i, ((k, lab), vals) in enumerate(zip(rows, grid)):
        for j, (p, v) in enumerate(zip(pos, vals)):
            same = v == ec[f"Ec{p}"]
            # light tints with black letters: MetRS-L rows violet, NP rows brown, the canonical L. parvula MetRS grey
            fc = "white" if same else (METRSL_LIGHT if (k.endswith("MetRSL") or k.startswith("Erysip_") or k == "TMalign")
                                       else (NP_LIGHT if k.startswith("NP_") else LIGHT))
            ax_ = axg
            ax_.add_patch(Rectangle((j, i), 0.94, 0.9, fc=fc, ec=LIGHT if same else "none", lw=0.3))
            ax_.text(j + 0.47, i + 0.47, v, ha="center", va="center", fontsize=FS_TINY, color=INK)
    for j in (9, 10):
        axg.add_patch(Rectangle((j - 0.04, -0.1), 1.0, len(rows) + 0.15, fc="none", ec=INK, lw=0.6))
    axg.set_xlim(0, len(pos)); axg.set_ylim(len(rows), -0.9)
    axg.set_xticks([j + 0.47 for j in range(len(pos))])
    axg.set_xticklabels([f"{p}{'†' if p in (256, 257, 260) else ''}" for p in pos], fontsize=FS_TINY, rotation=90)
    axg.xaxis.tick_top(); axg.tick_params(length=0, pad=1)
    axg.set_yticks([i + 0.45 for i in range(len(rows))]); axg.set_yticklabels([italic_taxa(r[1]) for r in rows], fontsize=FS_TINY)
    for sp_ in axg.spines.values():
        sp_.set_visible(False)
    ok_tm = all(tmr[p] == pk.loc["Lpar_MetRSL", f"Ec{p}"] for p in pos)
    R.check("d", "pocket: L. parvula MetRS-L at E. coli 12/13/14/15/52/253/256/257/260/297/301 = G M P Y D W S L P N Y (local L-INS-i) "
            "reproduced by the TM-align structural alignment", "analysis notes",
            "".join(tmr[p] for p in pos), ok_tm)
    R.check("d", "draft text 'invariant N/Y/F at E. coli I297/H301/Y260'", "draft text",
            f"structure: 260 -> {tmr[260]}; local alignment: {pk.loc['Lpar_MetRSL', 'Ec260']}", tmr[260] == "F",
            "analysis notes already flag Y260F as not robust (the representative MAFFT alignment gives F; L-INS-i and structure give P)")
    robust = [12, 13, 14, 15, 52, 253, 297, 301]
    aln, reps, cols, ecres = _aln_columns(robust)
    R.num("d", "n_representatives_in_alignment", len(reps))
    box = "/".join(f"{ec[f'Ec{p}']}{p}{grid[2][pos.index(p)]}" for p in (297, 301))
    R.num("d", "boxed", box)
    # footnote (numbering, filled / boxed / dagger) moved to the legend ; R.num 'boxed' and the alignment size carry its numbers
    rl = {k: v for k, v in reps.items() if k.split("|")[1] == "RL"}; rb = {k: v for k, v in reps.items() if k.split("|")[1] == "RB"}
    d1 = _logo(axl1, rl, cols, robust, f"MetRS-L in route-less genomes (n = {len(rl)} representatives)", ecres=ecres, xt=False, wrap=True)
    d2 = _logo(axl2, rb, cols, robust, f"MetRS-L in route-bearing genomes (n = {len(rb)})", ecres=ecres, wrap=True)
    if logos == "combined":
        plt.close(sc_)
        _logo(axc, reps, cols, robust, f"MetRS-L representatives (n = {len(reps)})", ecres=ecres)
    R.num("d", "logo_top", {"RL": {p: d1.iloc[i].idxmax() + f" {d1.iloc[i].max():.2f}" for i, p in enumerate(robust)},
                            "RB": {p: d2.iloc[i].idxmax() + f" {d2.iloc[i].max():.2f}" for i, p in enumerate(robust)}})
    pc = D.tsv("pocket_cons")
    R.src("d", D.PATHS["pocket_cons"], "cross-check only: pocket_conservation.tsv (route-less MetRS-L residue distribution at 297/301)", S + ":panel_d")
    for p, idx in ((297, robust.index(297)), (301, robust.index(301))):
        l1v = pc[(pc.site == "Met_pocket") & (pc.ref_resnum == p)].MetRSL_routeless.iloc[0]
        R.check("d", f"route-less MetRS-L residue distribution at E. coli {p} equals pocket_conservation.tsv", "pocket_conservation.tsv",
                f"recomputed {d1.iloc[idx].idxmax()}:{d1.iloc[idx].max():.2f} vs '{l1v}'", l1v.split()[0] == f"{d1.iloc[idx].idxmax()}:{d1.iloc[idx].max():.2f}")
    R.num("d", "tmalign_pocket", tm.to_dict("records"))


def panel_pocket_logos(axes, R):
    """Supplementary phylogeny/structure figure (2026-12-21 restructure): the route-less and route-bearing pocket logos of old Fig 3F
    (Fig 3E keeps the table and one logo over all representatives). Registers the alignment source, the representative count and the
    logo top residues (the same values as Fig 3E); the table part is drawn on a scratch page into a discarded registry."""
    import matplotlib.pyplot as plt
    sc_ = new_figure(80); axg = mm_axes(sc_, 25, 10, 45, 33)
    panel_d([axg, *axes], _Route(R, Registry("_pocket_table_scratch"), keys=("n_representatives_in_alignment", "logo_top"),
                                 files=(os.path.basename(D.PATHS["reps_aln"]),)))
    plt.close(sc_)


# ============================================================================ e. catalytic signatures
def panel_e(axes, R):
    a1, a2, b1, b2 = axes
    pos_high, pos_km = [21, 22, 23, 24], [332, 333, 334, 335, 336]
    aln, reps, cols, ecres = _aln_columns(pos_high + pos_km)
    R.src("e", D.PATHS["reps_aln"], "columns at E. coli MetRS 21-24 (HIGH) and 332-336 (KMSKS); subtype = KMSK[ST] regex on the representative",
          S + ":panel_e")
    full = {k: v.replace("-", "") for k, v in reps.items()}
    kms = {k: v for k, v in reps.items() if re.search(r"KMSK[ST]", full[k])}
    kas = {k: v for k, v in reps.items() if k not in kms}
    _logo(a1, kas, cols, pos_high, f"KASSS-type (n = {len(kas)})", ecres=ecres, xt=False)
    _logo(a2, kas, cols, pos_km, "", ecres=ecres, ylabel=False, xt=False)
    _logo(b1, kms, cols, pos_high, f"KMSKS-type (n = {len(kms)})", ecres=ecres)
    _logo(b2, kms, cols, pos_km, "", ecres=ecres, ylabel=False)
    # draft text: the KASSS subtype lacks the catalytic K335. Same column in this alignment, and the structural mapping of D1
    motif = {k: v for k, v in kas.items() if re.search(r"K[AS]SS", full[k])}
    c335 = lambda d: dict(collections.Counter(v[cols[335]] for v in d.values()).most_common())
    pmap = pd.read_csv(f"{EXPD}/data/position_map.tsv", sep="\t")
    pb = pmap[pmap.ortholog == "Bfib"].set_index("ecoli_pos_lit")
    R.src("e", f"{EXPD}/data/position_map.tsv", "TM-align (struct_resnum) of the D1 model on E. coli MetRS at K332 and K335", S + ":panel_e")
    R.num("e", "K335_column", dict(KASSS_type=c335(kas), KASSS_type_n=len(kas), KASSmotif=c335(motif), KASSmotif_n=len(motif),
                                   KMSKS_type=c335(kms), KMSKS_type_n=len(kms),
                                   D1_struct={"K332": f"{pb.loc[332, 'struct_aa']}{int(pb.loc[332, 'struct_resnum'])}",
                                              "K335": f"{pb.loc[335, 'struct_aa']}{int(pb.loc[335, 'struct_resnum'])}"}))
    h1_ = 1.0 + 4.95 / ax_mm(a1)[1]                     # 4.95 mm over the top logos (1.45 of the 11 mm axes until 2026-12-21)
    a1.text(0.5, h1_, "HIGH (21–24)", transform=a1.transAxes, ha="center", fontsize=FS_TINY, color=INK)
    a2.text(1.0, h1_, "KMSKS (332–336)", transform=a2.transAxes, ha="right", fontsize=FS_TINY, color=INK)   # wider than its axes, which end 1 mm inside the page
    R.num("e", "subtypes", dict(KASSS=len(kas), KMSKS=len(kms)))
    R.num("e", "ecoli_reference", "".join(ecres[p] for p in pos_high) + " / " + "".join(ecres[p] for p in pos_km))
    for ax in (a2, b2):
        ax.set_ylabel("")
    _subtype_census(R)


def _subtype_census(R):
    """draft text (legend of Fig 3E): MetRS-L subtypes over all carriers, one MetRS-L per genome (
    metrsl_seq_analysis.py -> profile/metrsl/gtdb_metrsl.faa), by host route status. Recomputed here with the rule of the 
    metrsl_subtypes.py (KMSKS-type: KMSK[ST] and no K[AS]SS; KASSS-type: K[AS]SS and no KMSK[ST]); raises unless it equals the two
    tables, the carrier set and status equal the census (metrsl_per_genome: relaxed call; RL = high-quality route-less, RB =
    high-quality route-bearing incl. bearing_rescued, NA = the rest) and the draft values hold."""
    fa = f"{GEN}/profile/metrsl/gtdb_metrsl.faa"
    R.src("e", fa, "one MetRS-L per carrier (header acc|status|family|genus); subtype by KMSK[ST] / K[AS]SS (metrsl_subtypes.py rule)",
          S + ":_subtype_census")
    rows, h, sq = [], None, []

    def flush():
        if h is None:
            return
        f_ = h.split("|")
        if len(f_) != 4:
            raise ValueError(f"gtdb_metrsl.faa: header {h!r} is not acc|status|family|genus")
        q = "".join(sq)
        km, ka = bool(re.search(r"KMSK[ST]", q)), bool(re.search(r"K[AS]SS", q))
        rows.append(dict(acc=f_[0], status=f_[1], family=f_[2], subtype="KMSKS-type" if km and not ka else "KASSS-type" if ka and not km
                         else ("both_motifs" if km and ka else "neither_motif")))
    for line in open(fa):
        if line.startswith(">"):
            flush(); h, sq = line[1:].strip(), []
        else:
            sq.append(line.strip())
    flush()
    d = pd.DataFrame(rows)
    ST3 = ("RL", "RB", "NA")
    if d.acc.duplicated().any() or set(d.status) - set(ST3):
        raise ValueError("gtdb_metrsl.faa: duplicate genomes or unknown status codes")
    cen = d.groupby(["subtype", "status"]).size().unstack(fill_value=0).reindex(columns=list(ST3), fill_value=0)
    # the two tables
    t1 = pd.read_csv(f"{D.GTAB}/metrsl_subtypes.tsv", sep="\t").set_index("subtype")
    fam_fn = f"{GEN}/profile/metrsl/metrsl_subtypes_by_family.tsv"
    t2 = pd.read_csv(fam_fn, sep="\t", keep_default_na=False)
    R.src("e", [f"{D.GTAB}/metrsl_subtypes.tsv", fam_fn], "metrsl_subtypes.py outputs (subtype x status; family x subtype x status): must "
          "equal the recomputation", S + ":_subtype_census")
    re2 = d.groupby(["family", "subtype", "status"]).size().unstack("status", fill_value=0).reindex(columns=list(ST3), fill_value=0)
    l2 = t2.set_index(["family", "subtype"])[list(ST3)]
    if (sorted(t1.index) != sorted(cen.index) or any(int(t1.loc[k, st_]) != int(cen.loc[k, st_]) for k in cen.index for st_ in ST3)
            or sorted(l2.index) != sorted(re2.index) or not (l2.sort_index().values == re2.sort_index().values).all()):
        raise ValueError("MetRS-L subtype census: the recomputation from gtdb_metrsl.faa differs from the metrsl_subtypes tables")
    # the carrier set and route status equal the census calls
    pg = D.metrsl_pg()
    car = pg[pg.metrsl].copy()
    car["st"] = np.where(car.hq & (car.final == "routeless"), "RL", np.where(car.hq & car.final.isin(["bearing", "bearing_rescued"]), "RB", "NA"))
    if dict(zip(car.acc, car.st)) != dict(zip(d.acc, d.status)):
        raise ValueError("MetRS-L subtype census: gtdb_metrsl.faa carriers or status differ from metrsl_per_genome (relaxed call)")
    na_unres = int(((car.st == "NA") & car.hq).sum())
    tot = {k: {st_: int(cen.loc[k, st_]) for st_ in ST3} for k in cen.index}
    rbk = d[(d.subtype == "KASSS-type") & (d.status == "RB")].family.value_counts()
    top5 = [[f_, int(n_)] for f_, n_ in rbk.head(5).items()]
    bv = d[d.family == "Bacteriovoracaceae"].groupby(["subtype", "status"]).size()
    bvd = {k: {st_: int(bv.get((k, st_), 0)) for st_ in ST3} for k in sorted({k for k, _ in bv.index})}
    R.num("e", "subtype_census", dict(carriers=int(len(d)), by_status={st_: int((d.status == st_).sum()) for st_ in ST3}, subtypes=tot,
                                      NA_high_quality_unresolved=na_unres, NA_not_high_quality=int((d.status == "NA").sum()) - na_unres,
                                      rb_kasss_n=int(rbk.sum()), rb_kasss_top5=top5, bacteriovoracaceae=bvd))
    want = {"KASSS-type": [265, 1526, 950], "KMSKS-type": [70, 74, 118], "neither_motif": [8, 23, 24]}
    want_top = [["Coriobacteriaceae", 693], ["Eggerthellaceae", 188], ["Ruminococcaceae", 152], ["Atopobiaceae", 111], ["Lachnospiraceae", 109]]
    got = {k: [tot.get(k, {}).get(st_, 0) for st_ in ST3] for k in want}
    ok = (len(d) == 3058 and got == want and set(tot) == set(want) and top5 == want_top
          and bvd.get("KMSKS-type", {}).get("RL") == 65 and bvd.get("KMSKS-type", {}).get("RB") == 2)
    R.check("e", "draft text: 3,058 carriers; KASSS 265/1,526/950, KMSKS 70/74/118, neither 8/23/24 (route-less/route-bearing/not-HQ); "
            "route-bearing KASSS: Coriobacteriaceae 693, Eggerthellaceae 188, Ruminococcaceae 152, Atopobiaceae 111, Lachnospiraceae 109; "
            "Bacteriovoracaceae KMSKS 65 route-less / 2 route-bearing", "draft text",
            dict(carriers=len(d), subtypes=got, top5=top5, bacteriovoracaceae=bvd), ok)
    if not ok:
        raise ValueError(f"MetRS-L subtype census differs from draft text: {got}, {top5}, {bvd}")


# ============================================================================ f. genomic context
def panel_f(ax, R):
    nd = D.tsv("neigh_raw"); nb = pd.read_csv(D.PATHS["neigh_dom"], sep="\t", index_col=0)
    mp = D.metrsl_pg()
    R.src("f", D.PATHS["neigh_raw"], "+-5 genes around MetRS-L in all route-less + a random sample of route-bearing carriers; Pfam-A domains per gene; "
          "offset 0 = MetRS-L itself", S + ":panel_f")
    R.src("f", D.PATHS["neigh_dom"], "cross-check of the per-domain carrier fractions", S + ":panel_f")
    R.src("f", D.PATHS["metrsl_per_genome"], "canonical MetRS co-presence among HQ MetRS-L carriers (n_metrs > 0)", S + ":panel_f")
    car = nd.groupby("acc").status.first()
    n_rl, n_rb = int((car == "RL").sum()), int((car == "RB").sum())
    flank = nd[nd.offset != 0]
    has = lambda dom: set(flank[flank.domains.fillna("").str.split("+").map(lambda ds: dom in ds)].acc)
    feats = [("GluRS (tRNA-synt_1c)", "tRNA-synt_1c"), ("QueA", "Queuosine_synth"), ("QueH", "QueH"), ("GNAT", "Acetyltransf_1"),
             ("cupin (Cupin_2)", "Cupin_2"), ("Lys N6-hydroxylase", "K_oxygenase")]     # registry keys (display: cap1)
    rows = []
    for lab, dom in feats:
        s_ = has(dom)
        k1 = int(sum(car.loc[a] == "RL" for a in s_)); k0 = int(sum(car.loc[a] == "RB" for a in s_))
        rows.append((lab, k1, n_rl, k0, n_rb))
        if dom in nb.index:
            ok = abs(k1 / n_rl - nb.loc[dom, "frac_routeless_carriers"]) < 1e-9 and abs(k0 / n_rb - nb.loc[dom, "frac_routebearing_carriers"]) < 1e-9
            R.check("f", f"{dom} carrier fractions equal neighbourhood_by_domain.tsv", "neighbourhood_by_domain.tsv",
                    f"{k1}/{n_rl} vs {k0}/{n_rb}", ok)
    self_ = nd[nd.offset == 0]
    fus = int(self_.domains.fillna("").str.contains("Cupin").sum())
    hqc = mp[mp.hq & mp.metrsl]
    parts = pd.concat([pd.read_csv(f_, sep="\t") for f_ in sorted(glob.glob(f"{D.CEN}/metrsl/part_*.tsv"))])
    parts = parts[parts.pid.notna()]
    tcm = D.tc()["TIGR00398.1"]
    can = set(parts[(parts.score_metG >= tcm) & (parts.score_M > parts.score_L)].acc)
    co = int(hqc.acc.isin(can).sum()); co400 = int((hqc.n_metrs > 0).sum())
    R.src("f", sorted(glob.glob(f"{D.CEN}/metrsl/part_*.tsv")), f"canonical MetRS = protein with TIGR00398 (score_metG) >= trusted cutoff {tcm} "
          "and score_M > score_L", S + ":panel_f")
    R.num("f", "canonical_MetRS_variants", dict(TIGR00398_TC=[co, int(len(hqc))], n_metrs_scoreM400=[co400, int(len(hqc))]))
    R.num("f", "flanks", {r[0]: [r[1], r[2], r[3], r[4]] for r in rows})
    R.num("f", "cupin_fusion", [fus, int(len(self_))]); R.num("f", "canonical_MetRS_copresence", [co, int(len(hqc))])
    R.check("f", "no cupin fusion in 743 carriers (analysis notes; draft text)", "draft text", f"fusion {fus}/{len(self_)}", fus == 0 and len(self_) == 743)
    R.check("f", "canonical MetRS co-present in 98.7% (1,948/1,973) of HQ carriers (analysis notes; draft text)", "draft text",
            f"TIGR00398>=TC: {co}/{len(hqc)} = {co / len(hqc):.3f}; per-genome n_metrs (score_M>=400): {co400}/{len(hqc)} = {co400 / len(hqc):.3f}",
            co == 1948, "the definition is not recorded; the value depends on the canonical-MetRS threshold")
    xr = max(max(k1 / n1, k0 / n0) for _, k1, n1, k0, n0 in rows)
    ax.set_xlim(0, max(0.5, np.ceil((xr + 0.12) * 10) / 10)); ax.set_xticks([0, 0.25, 0.5])
    wmm = ax.get_position().width * fig_mm(ax)[0]; hmm_ = ax.get_position().height * fig_mm(ax)[1]
    u_ = ax.get_xlim()[1] / wmm                                   # data units per mm
    for i, (lab, k1, n1, k0, n0) in enumerate(rows):
        ax.barh(i - 0.19, k1 / n1, height=0.36, color=RL, lw=0, zorder=3)
        ax.barh(i + 0.19, k0 / n0, height=0.36, color=BEARING, lw=0, zorder=3)
        x1, x0 = k1 / n1 + 0.8 * u_, k0 / n0 + 0.8 * u_
        w1 = (text_mm(f"{k1}", FS_TINY) + 0.8) * u_
        if x1 - (text_mm(f"{k0}", FS_TINY) + 0.8) * u_ < x0 < x1 + w1:   # two short bars: the lower count steps right of the upper one
            x0 = x1 + w1
        ax.text(x1, i - 0.19, f"{k1}", va="center", fontsize=FS_TINY, color=INK)     # thinned: the
        ax.text(x0, i + 0.19, f"{k0}", va="center", fontsize=FS_TINY, color=INK)     # counts; n per group in the key
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([cap1(r[0]) for r in rows], fontsize=FS_TINY)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    xl_ = ax.set_xlabel("Carriers with the gene within ±5 genes", fontsize=FS_SMALL)
    xl_.set_horizontalalignment("left"); ax.xaxis.set_label_coords(-24.0 / wmm, -4.0 / hmm_)
    clean_ax(ax, "x"); ax.tick_params(axis="y", length=0)
    ax.legend([Rectangle((0, 0), 1, 1, fc=RL), Rectangle((0, 0), 1, 1, fc=BEARING)], [f"Route-less carriers (n = {n_rl})", f"Route-bearing carriers (n = {n_rb})"],
              loc="lower left", fontsize=FS_TINY, bbox_to_anchor=(-24.0 / wmm, 1.0), ncol=2, borderaxespad=0.2, columnspacing=0.8)
    rp = pd.read_csv(f"{D.GTAB}/rs18740_partner.tsv", sep="\t")
    R.src("f", f"{D.GTAB}/rs18740_partner.tsv", "section colocation_pm3: RS18740 homolog within +-3 genes of MetRS-L (k/n per group)", S + ":panel_f")
    co3 = rp[rp.section == "colocation_pm3"]
    k3, n3 = int(co3.k.sum()), int(co3.n.sum())
    R.num("f", "rs18740_colocation", [k3, n3])
    hq_rc = int(hqc.final.isin(["routeless", "bearing", "bearing_rescued"]).sum())     # HQ carriers with a route call
    if hq_rc != n3:
        raise ValueError(f"RS18740 colocation denominator {n3} != HQ MetRS-L carriers with a route call {hq_rc}")
    R.num("f", "hq_carriers", dict(all=int(len(hqc)), with_route_call=hq_rc, without_route_call=int(len(hqc)) - hq_rc))
    # the fusion / canonical-MetRS / RS18740 sentence is in the legend ; its numbers are registered above


# ============================================================================ g. rate on loss stems (RER)
def panel_g(ax, R):
    mr = D.tsv("metrsl_rer").set_index("gene"); core = D.tsv("core_rer")
    R.src("g", D.PATHS["metrsl_rer"], "within_routeless_median, stem_residuals (MetRSL, MetRS)", S + ":panel_g")
    R.src("g", D.PATHS["core_rer"], "fg_median of the core genes (calibration)", S + ":panel_g")
    v = core.fg_median.dropna().values
    ax.hist(v, bins=np.linspace(np.floor(v.min() * 20) / 20, np.ceil(v.max() * 20) / 20, 25), color=MID2, ec="white", lw=0.5, zorder=2)
    out = {}
    for g_, col in (("MetRSL", MV), ("MetRS", CANON)):
        x = float(mr.loc[g_, "within_routeless_median"])
        pct = 100 * float((v < x).mean())
        ax.axvline(x, color=col, lw=1.0, zorder=3)
        out[g_] = dict(median=x, percentile=round(pct, 1), p=float(mr.loc[g_, "p_within_vs_bearing_two_sided"]),
                       stems=f"{int(mr.loc[g_, 'stems_positive'])}/{int(mr.loc[g_, 'n_stems'])}")
    ymax = ax.get_ylim()[1]
    # line names above the plot, one baseline, each flush with its line (inside the axes "MetRS" crossed the y-axis spine and the
    # tallest bar); the MetRS-L descriptors stay inside, right of its line, where the bars are low
    tr, g_ = ax.get_xaxis_transform(), 0.6 / ax_mm(ax)[1]
    ax.text(out["MetRS"]["median"], 1 + g_, f"MetRS {out['MetRS']['median']:.3f} ", transform=tr, fontsize=FS_TINY, va="bottom", ha="right",
            color=INK)
    ax.text(out["MetRSL"]["median"], 1 + g_, f" MetRS-L {out['MetRSL']['median']:.3f}", transform=tr, fontsize=FS_TINY, va="bottom", ha="left",
            color=INK)
    ax.text(out["MetRSL"]["median"], ymax * 0.98, f" {out['MetRSL']['percentile']:.0f}th pct;\n stems faster {out['MetRSL']['stems']}",
            fontsize=FS_TINY, va="top", color=INK)
    ax.set_xticks([x_ for x_ in (-0.2, 0.0, 0.2, 0.4) if ax.get_xlim()[0] <= x_ <= ax.get_xlim()[1]])
    ax.set_xlabel("RER within route-less clades\n(median residual)", fontsize=FS_SMALL, linespacing=1.05); ax.set_ylabel("Core genes", fontsize=FS_SMALL)
    clean_ax(ax, "y")
    R.num("g", "rer", out); R.num("g", "n_core", int(len(v)))
    R.check("g", "MetRS-L within-route-less median 0.036 at the 87th percentile of 363 core genes; 6/8 stems positive (analysis notes)",
            "analysis notes", f"{out['MetRSL']['median']} at {out['MetRSL']['percentile']}th of {len(v)}; {out['MetRSL']['stems']}",
            abs(out["MetRSL"]["median"] - 0.036) < 1e-6 and round(out["MetRSL"]["percentile"]) == 87 and out["MetRSL"]["stems"] == "6/8")


# ============================================================================ i. T-box upstream of MetRS-L (descriptive)
def panel_i(axes, R, parts=("spec", "anti", "lys")):
    """MetRS-L T-boxes. parts: 'spec' = specifier codon at the calibrated window (Fig 2H), 'anti' = antiterminator
    N and 'lys' = the Lys-pattern test (both Extended Data); axes are given for these parts, in order. A part not drawn is computed on
    a scratch page and its numbers and checks go to a discarded registry, so each part registers only under the figure that shows it."""
    import matplotlib.pyplot as plt
    axl = list(axes)
    if len(axl) != len(parts) or not set(parts) <= {"spec", "anti", "lys"}:
        raise ValueError(f"panel_i: parts {parts} for {len(axl)} axes")
    given = dict(zip(parts, axl))
    scratch = new_figure(80)
    ax1, ax2, ax3 = (given[p_] if p_ in given else mm_axes(scratch, 10, 10, 30, 20) for p_ in ("spec", "anti", "lys"))
    junk = Registry("_tbox_scratch")
    Rs, Ra, Rl = (R if p_ in given else junk for p_ in ("spec", "anti", "lys"))
    tb = pd.read_csv(f"{OM}/metrsl_tbox_per_carrier.tsv", sep="\t")
    sp = pd.read_csv(f"{OM}/tbox_calib_specifier.tsv", sep="\t", comment="#")
    at = pd.read_csv(f"{OM}/tbox_calib_antiterminator_WC_all_discs.tsv", sep="\t", comment="#")
    R.src("i", f"{OM}/metrsl_tbox_per_carrier.tsv", "tbox in {self, opstart}; codon_K, codon_Kplus1, Met/Lys/Gln_frame_any, antiterminator_N, route "
          "(RF00230 cmsearch of the MetRS-L carriers)", S + ":panel_i")
    (Rs if "spec" in given else Ra).src("i", [f"{OM}/tbox_calib_specifier.tsv", f"{OM}/tbox_calib_antiterminator_WC_all_discs.tsv"],
          "canonical-aaRS T-box calibration: cognate codon at the specifier window (aa M row = canonical MetRS); antiterminator N", S + ":panel_i")
    hdr = open(f"{OM}/tbox_calib_specifier.tsv").read().split("\n")
    acc_line = [l for l in hdr if "pooled held-out accuracy" in l]
    held = float(re.search(r"pooled held-out accuracy ([\d.]+)", acc_line[0]).group(1)) if acc_line else np.nan
    t = tb[tb.tbox.isin(["self", "opstart"])].copy()
    Rs.num("i", "n_carriers", int(len(tb))); Rs.num("i", "n_tbox", int(len(t)))
    Rs.num("i", "n_tbox_by_kind", {k: int(v) for k, v in t.tbox.value_counts().items()})
    Rs.check("i", "221 of 3,063 MetRS-L genes have a T-box; 9 in route-less genomes", "analysis notes",
            f"{len(t)}/{len(tb)}; route-less {int((t.route == 'routeless').sum())}", len(t) == 221 and len(tb) == 3063 and int((t.route == "routeless").sum()) == 9)
    groups = [("route-bearing HQ", t[t.route == "bearing"]), ("route-less HQ", t[t.route == "routeless"]), ("not HQ", t[t.route == "not_HQ"])]
    show = {"route-bearing HQ": "Route-bearing", "route-less HQ": "Route-less", "not HQ": "Other genomes"}   # registry keys unchanged
    cats = [("CAA", "CAA (Gln)", PAL["codon_CAA"]), ("CAG", "CAG (Gln)", PAL["codon_CAG"]), ("GAC", "GAC (Asp)", PAL["codon_GAC"]),
            ("other", "Other / unreadable", PAL["codon_other"])]
    out = {}
    for i, (lab, x) in enumerate(groups):
        c = x.codon_K.fillna("other").where(x.codon_K.isin(["CAA", "CAG", "GAC"]), "other")
        cnt = c.value_counts()
        left = 0
        for k, nm, col in cats:
            v = int(cnt.get(k, 0))
            if v:
                ax1.barh(i, v / len(x), left=left, height=0.6, color=col, ec=PAL["codon_other_edge"] if k == "other" else "white", lw=0.4,
                         zorder=3)
                if v / len(x) > 0.12:
                    ax1.text(left + v / len(x) / 2, i, str(v), ha="center", va="center", fontsize=FS_TINY, color=INK)
                left += v / len(x)
        ax1.text(1.02, i, f"n = {len(x)}", va="center", fontsize=FS_TINY, color=INK)
        out[lab] = dict(n=int(len(x)), codon_K=cnt.to_dict(), Lys_K1=int((x.codon_Kplus1 == "AAG").sum() + (x.codon_Kplus1 == "AAA").sum()),
                        Met_any=int(x.Met_frame_any.fillna(0).sum()), antiN=x.antiterminator_N.value_counts().to_dict())
    m_row = sp[sp.aa == "M"].iloc[0]
    AUG_C = PAL["codon_AUG"]     # AUG (Met): a tint of the canonical MetRS blue (black text)
    ax1.barh(3.3, m_row.cognate_at_K / m_row.n_readable, height=0.6, color=AUG_C, lw=0, zorder=3)
    ax1.barh(3.3, 1 - m_row.cognate_at_K / m_row.n_readable, left=m_row.cognate_at_K / m_row.n_readable, height=0.6, color=PAL["codon_other"],
             ec=PAL["codon_other_edge"], lw=0.4, zorder=3)
    ax1.text(1.02, 3.3, f"n = {int(m_row.n_readable)}", va="center", fontsize=FS_TINY, color=INK)
    ax1.text(m_row.cognate_at_K / m_row.n_readable / 2, 3.3, f"AUG {int(m_row.cognate_at_K)}", ha="center", va="center", fontsize=FS_TINY, color=INK)
    ax1.set_yticks([0, 1, 2, 3.3]); ax1.set_yticklabels([show[g[0]] for g in groups] + ["Canonical MetRS\nT-boxes"], fontsize=FS_TINY)
    ax1.set_ylim(3.8, -0.6); ax1.set_xlim(0, 1); ax1.set_xticks([0, 0.5, 1])
    ax1.set_xlabel("Fraction of T-boxes", fontsize=FS_SMALL)          # plain label (was "Specifier codon at the calibrated window")
    clean_ax(ax1, "x"); ax1.tick_params(axis="y", length=0)
    ax1.legend([Rectangle((0, 0), 1, 1, fc=c, ec=PAL["codon_other_edge"] if k == "other" else "none", lw=0.4) for k, _, c in cats]
               + [Rectangle((0, 0), 1, 1, fc=AUG_C)], [n for _, n, _ in cats] + ["AUG (Met)"],
               loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=FS_TINY, handlelength=0.8, columnspacing=0.6, labelspacing=0.2)
    met_any = int(t.Met_frame_any.fillna(0).sum()); lys = int(t.Lys_frame_any.fillna(0).sum())
    Rs.num("i", "groups", out); Rs.num("i", "Met_frame_any", met_any); Rs.num("i", "Lys_frame_any", lys)
    Rs.num("i", "calibration", dict(specifier_heldout=held, Q_class_n=int(sp[sp.aa == "Q"].n_tbox.iloc[0]),
                                   MetRS_AUG=[int(m_row.cognate_at_K), int(m_row.n_readable)]))
    # antiterminator N by group
    for i, (lab, x) in enumerate(groups):
        c = x.antiterminator_N.fillna("NA").value_counts()
        left = 0
        for k, col in (("C", PAL["codon_CAA"]), ("T", PAL["codon_CAG"]), ("NA", PAL["codon_other"])):
            v = int(sum(c.get(kk, 0) for kk in ([k] if k != "NA" else [kk for kk in c.index if kk not in ("C", "T")])))
            if v:
                ax2.barh(i, v / len(x), left=left, height=0.6, color=col, ec=PAL["codon_other_edge"] if k == "NA" else "white", lw=0.4,
                         zorder=3)
                if v / len(x) > 0.15:
                    ax2.text(left + v / len(x) / 2, i, str(v), ha="center", va="center", fontsize=FS_TINY, color=INK)
                left += v / len(x)
    ax2.set_yticks([0, 1, 2]); ax2.set_yticklabels([] if "spec" in given else [show[g_[0]] for g_ in groups], fontsize=FS_TINY)
    ax2.set_ylim(3.8 if "spec" in given else 2.6, -0.6)     # alone (Extended Data), no empty slot for the canonical row of 'spec'
    ax2.set_xlim(0, 1); ax2.set_xticks([0, 0.5, 1])
    ax2.set_xlabel("Antiterminator N", fontsize=FS_SMALL)
    clean_ax(ax2, "x"); ax2.tick_params(axis="y", length=0)
    ax2.legend([Rectangle((0, 0), 1, 1, fc=c, ec=e, lw=0.4) for c, e in ((PAL["codon_CAA"], "none"), (PAL["codon_CAG"], "none"),
                                                                        (PAL["codon_other"], PAL["codon_other_edge"]))], ["C (pairs G73)", "U (pairs A73)", "Other"],
               loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=FS_TINY, handlelength=0.8, columnspacing=0.6)
    Ra.num("i", "antiterminator_by_group", {lab: dict(n=int(len(x)), C=int((x.antiterminator_N == "C").sum()), T=int((x.antiterminator_N == "T").sum()),
                                                      other=int((~x.antiterminator_N.isin(["C", "T"])).sum())) for lab, x in groups})
    q = int(sp[sp.aa == "Q"].n_tbox.iloc[0])
    w2_ = ax2.get_position().width * fig_mm(ax2)[0]
    # 'Descriptive, not a calibrated call' and the T-box counts / calibration / prior readings are in the legend
    Rs.check("i", "no AUG anywhere in MetRS-L T-boxes", "analysis notes", f"Met_frame_any sum = {met_any}", met_any == 0)
    # Lys-pattern test: both groups on both metrics. Preferred source: table tbox_lys_pattern_test.tsv (long format
    # group/metric/k/n); until it lands: canonical LysRS T-boxes from the completed job log, MetRS-L from metrsl_tbox_per_carrier.tsv.
    lt_fn = f"{OM}/tbox_lys_pattern_test.tsv"
    if os.path.exists(lt_fn):
        lt = pd.read_csv(lt_fn, sep="\t", comment="#")
        need = {"group", "n", "CAA_at_K", "AAA_or_AAG_at_K"}
        if not need <= set(lt.columns):
            raise ValueError(f"tbox_lys_pattern_test.tsv has columns {list(lt.columns)}; panel_i expects {sorted(need)}: update panel_i")
        Rl.src("i", lt_fn, "rows 'canonical LysRS T-boxes' and 'MetRS-L T-box rows (incl. operon-start windows)'; columns n, CAA_at_K, "
              "AAA_or_AAG_at_K", S + ":panel_i")
        lt = lt.set_index("group")
        gl, gm = "canonical LysRS T-boxes", "MetRS-L T-box rows (incl. operon-start windows)"
        if gl not in lt.index or gm not in lt.index:
            raise ValueError(f"tbox_lys_pattern_test.tsv groups {list(lt.index)}")
        vals = {("Lys", "CAA"): (int(lt.loc[gl, "CAA_at_K"]), int(lt.loc[gl, "n"])), ("Lys", "AAA"): (int(lt.loc[gl, "AAA_or_AAG_at_K"]), int(lt.loc[gl, "n"])),
                ("MetRS-L", "CAA"): (int(lt.loc[gm, "CAA_at_K"]), int(lt.loc[gm, "n"])), ("MetRS-L", "AAA"): (int(lt.loc[gm, "AAA_or_AAG_at_K"]), int(lt.loc[gm, "n"]))}
        go = "MetRS-L T-boxes, own window only"
        if go in lt.index:
            Rl.num("i", "lys_test_own_window", dict(n=int(lt.loc[go, "n"]), CAA_at_K=int(lt.loc[go, "CAA_at_K"]),
                                                   AAA_or_AAG_at_K=int(lt.loc[go, "AAA_or_AAG_at_K"])))
        ga = "all canonical aaRS T-boxes"
        if ga in lt.index:
            Rl.num("i", "all_canonical_aaRS_CAA_at_K", [int(lt.loc[ga, "CAA_at_K"]), int(lt.loc[ga, "n"])])
        src_note = "table"
    else:
        lg = sorted(glob.glob(f"{GEN}/omics/logs/lystest_*.log"))
        if not lg:
            raise FileNotFoundError("Lys-pattern test: neither tbox_lys_pattern_test.tsv nor the job log")
        txt = open(lg[-1]).read()
        Rl.src("i", lg[-1], "canonical LysRS T-boxes: n, CAA at K, AAA/AAG at K (parsed from the completed job log; table pending)", S + ":panel_i")
        nl = int(re.search(r"canonical LysRS T-boxes: (\d+)", txt).group(1))
        m1 = re.search(r"CAA at K: (\d+) \| CAA at K and AAG at K\+1: (\d+) \| AAA/AAG at K: (\d+)", txt)
        kk = t.codon_K
        vals = {("Lys", "CAA"): (int(m1.group(1)), nl), ("Lys", "AAA"): (int(m1.group(3)), nl),
                ("MetRS-L", "CAA"): (int((kk == "CAA").sum()), int(len(t))), ("MetRS-L", "AAA"): (int(kk.isin(["AAA", "AAG"]).sum()), int(len(t)))}
        src_note = "job log + per-carrier table"
    Rl.num("i", "lys_test", {f"{a} {b}": list(v) for (a, b), v in vals.items()} | {"source": src_note})
    Rl.check("i", "canonical Lys T-boxes have CAA at K in 0/102; MetRS-L T-boxes have AAA/AAG at K in 0", "analysis notes",
            f"Lys CAA {vals[('Lys', 'CAA')]}; MetRS-L AAA/AAG {vals[('MetRS-L', 'AAA')]}",
            vals[("Lys", "CAA")] == (0, 102) and vals[("MetRS-L", "AAA")] == (0, 228))
    for j, mk in enumerate(("CAA", "AAA")):
        for dx, grp_, col in ((-0.19, "Lys", MID), (0.19, "MetRS-L", MV)):
            k_, n_ = vals[(grp_, mk)]
            ax3.bar(j + dx, k_ / n_, width=0.36, color=col, lw=0, zorder=3)
            ax3.text(j + dx, k_ / n_ + 0.02, f"{k_}/{n_}", ha="center", va="bottom", rotation=90, fontsize=FS_TINY, color=INK)
    lys = dict(n=vals[("Lys", "CAA")][1]); ml = dict(n=vals[("MetRS-L", "CAA")][1])
    ax3.set_xticks([0, 1]); ax3.set_xticklabels(["CAA\nat K", "AAA/AAG\nat K"], fontsize=FS_TINY)
    ax3.set_ylim(0, 1.35); ax3.set_yticks([0, 0.5, 1]); ax3.set_ylabel("Fraction of T-boxes", fontsize=FS_SMALL)
    clean_ax(ax3, "y")
    ax3.legend([Rectangle((0, 0), 1, 1, fc=MID), Rectangle((0, 0), 1, 1, fc=MV)], [f"LysRS T-boxes (n = {lys['n']})",
               f"MetRS-L T-boxes (n = {ml['n']})"], loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=FS_TINY, handlelength=0.8, borderaxespad=0.2,
               title="Lys-pattern test", title_fontsize=FS_TINY, alignment="left")
    Rs.check("i", "specifier calibration 0.909; Gln class n = 1", "analysis notes", f"{held}; Q n={q}", abs(held - 0.909) < 0.001 and q == 1)
    plt.close(scratch)


# ============================================================================ h (new). R. albus 7: operon and expression
def panel_h_expr(axes, R, parts=("operon", "expr")):
    """R. albus 7: pRUMAL02 co-transcription (part 'operon': genes, depth profile, spanning read pairs) and MetRS-L vs aaRS expression
    across runs (part 'expr': TPM scatter). 2026-12-21 restructure: Fig 2G draws the operon, Fig S5 the scatter; a part not drawn is
    computed on a scratch page into a discarded registry, so each part registers only under the figure that shows it."""
    import matplotlib.pyplot as plt
    if len(axes) != len(parts) or not set(parts) <= {"operon", "expr"}:
        raise ValueError(f"panel_h_expr: parts {parts} for {len(axes)} axes")
    given = dict(zip(parts, axes))
    scratch = new_figure(80)
    axo, axe = (given[p_] if p_ in given else mm_axes(scratch, 10, 10, 60, 20) for p_ in ("operon", "expr"))
    junk = Registry("_expr_scratch")
    Ro, Re = (R if p_ in given else junk for p_ in ("operon", "expr"))
    gff = f"{GEN}/interact/strain_annot/ncbi_dataset/data/GCF_000179635.2/genomic.gff"
    qdir = f"{GEN}/omics/quant/GCF_000179635.2"
    cot = pd.read_csv(f"{OM}/ralbus_pRUMAL02_cotranscription.tsv", sep="\t")
    pr = pd.read_csv(f"{OM}/rnaseq_per_run.tsv", sep="\t"); sm = pd.read_csv(f"{OM}/rnaseq_summary.tsv", sep="\t")
    rob = pd.read_csv(f"{OM}/rnaseq_robustness.tsv", sep="\t")
    Ro.src("h", gff, "pRUMAL02 (NC_014825.1) genes and CDS products, positions 1-6000", S + ":panel_h_expr")
    Ro.src("h", qdir, "per-run pRUMAL02_1_6000.depth (every R. albus 7 run listed in ralbus_pRUMAL02_cotranscription.tsv bowtie2/samtools)", S + ":panel_h_expr")
    Ro.src("h", f"{OM}/ralbus_pRUMAL02_cotranscription.tsv", "read pairs spanning gltX>RS18740 and RS18740>MetRS-L (paired-end runs)", S + ":panel_h_expr")
    Re.src("h", [f"{OM}/rnaseq_per_run.tsv", f"{OM}/rnaseq_summary.tsv"], "R. albus 7 runs: MetRSL_TPM, aaRS_median_TPM; summary ratios",
          S + ":panel_h_expr")
    Re.src("h", f"{OM}/rnaseq_robustness.tsv", "row 'all 27 runs (study-centred)' x module aaRS_minus_gltX: rho_MetRSL_module, "
          "MetRSL_pct_all_expressed, partial_rho_given_gltX, partial_MetRSL_pct_all_expressed; 'leave out study *' rows (same module) for the range",
          S + ":panel_h_expr")
    g = pd.read_csv(gff, sep="\t", comment="#", header=None, names=["seq", "src", "type", "start", "end", "score", "strand", "phase", "attr"])
    n_gltx_genome = int(((g.type == "CDS") & g.attr.str.contains("product=glutamate--tRNA ligase", regex=False)).sum())
    g = g[(g.seq == "NC_014825.1") & (g.start < 6000)]
    cds = g[g.type == "CDS"].copy()
    cds["locus"] = cds.attr.str.extract(r"locus_tag=([^;]+)")[0]
    cds["product"] = cds.attr.str.extract(r"product=([^;]+)")[0]
    ra = sm[sm.species.str.startswith("Ruminococcus albus")].iloc[0]
    mloc = ra.MetRSL_locus
    def lab(r):
        if r.locus == mloc:
            return "MetRS-L"
        if isinstance(r["product"], str) and "glutamate--tRNA ligase" in r["product"]:
            return "gltX"
        return r.locus.replace("RUMAL_", "")
    cds["label"] = cds.apply(lab, axis=1)
    if not (cds.label == "MetRS-L").any() or not (cds.label == "gltX").any():
        raise ValueError("gltX or MetRS-L not found in the pRUMAL02 GFF window")
    m_ = cds[cds.label == "MetRS-L"].iloc[0]
    runs = list(cot.run)
    P = []
    for run in runs:
        dp = pd.read_csv(f"{qdir}/{run}/pRUMAL02_1_6000.depth", sep="\t", header=None, names=["chr", "pos", "depth"])
        v = dp.set_index("pos").depth.reindex(range(1, 6001), fill_value=0).values.astype(float)
        P.append(v / max(v[m_.start - 1:m_.end].mean(), 1e-9))
    P = np.array(P); x = np.arange(1, 6001)
    q1, med, q3 = np.percentile(P, [25, 50, 75], axis=0)
    axo.fill_between(x, np.clip(q1, 1e-3, None), np.clip(q3, 1e-3, None), color=MID, alpha=0.45, lw=0)
    axo.plot(x, np.clip(med, 1e-3, None), color=INK, lw=0.6)
    axo.set_yscale("log"); axo.set_ylim(5e-3, 40); axo.set_xlim(1, 6000)
    import matplotlib.transforms as mtransforms
    tr = mtransforms.blended_transform_factory(axo.transData, axo.transAxes)
    for r in cds.itertuples():
        y0 = 0.93; h = 0.08; head = 120
        col = MV if r.label == "MetRS-L" else (DARK if r.label == "gltX" else MID2)
        a, b = r.start, r.end
        if r.strand == "+":
            poly = [(a, y0 - h / 2), (b - head, y0 - h / 2), (b, y0), (b - head, y0 + h / 2), (a, y0 + h / 2)]
        else:
            poly = [(b, y0 - h / 2), (a + head, y0 - h / 2), (a, y0), (a + head, y0 + h / 2), (b, y0 + h / 2)]
        from matplotlib.patches import Polygon as _Poly
        axo.add_patch(_Poly(poly, closed=True, transform=tr, fc=col, ec="none", clip_on=False))
        if r.label in ("gltX", "RS18740", "MetRS-L"):
            axo.text((a + b) / 2, y0 + 0.07, r.label, transform=tr, ha="center", va="bottom", fontsize=FS_TINY,
                     style="italic" if r.label == "gltX" else "normal")
    axo.set_ylabel("Depth / MetRS-L\nmean", fontsize=FS_SMALL, linespacing=1.05)
    axo.set_xticks([1, 2000, 4000, 6000]); axo.set_xticklabels(["1", "2,000", "4,000", "6,000"])
    axo.set_xlabel("pRUMAL02 (NC_014825.1) position", fontsize=FS_SMALL, labelpad=1)
    clean_ax(axo)
    pe = pr[(pr.species.str.startswith("Ruminococcus albus")) & (pr.layout == "PE")].run
    c2 = cot[cot.run.isin(pe)]
    sp1, sp2 = c2["span_pairs gltX>RS18740"], c2["span_pairs RS18740>MetRS-L"]
    # read pairs spanning each junction (min-max per paired-end run) as arcs between the gene midpoints, above the gene labels
    # the run counts and the median/IQR note are in the legend
    from matplotlib.patches import Arc
    mid_ = {r.label: (r.start + r.end) / 2 for r in cds.itertuples()}
    for (g1, g2), sp_ in ((("gltX", "RS18740"), sp1), (("RS18740", "MetRS-L"), sp2)):
        xc, wd = (mid_[g1] + mid_[g2]) / 2, abs(mid_[g2] - mid_[g1])
        axo.add_patch(Arc((xc, 1.24), wd, 0.36, theta1=0, theta2=180, transform=tr, color=INK2, lw=0.6, clip_on=False))
        axo.text(xc, 1.24 + 0.19, f"{int(sp_.min())}–{int(sp_.max())}", transform=tr, ha="center", va="bottom", fontsize=FS_TINY, color=INK)
    Ro.num("h", "operon", dict(n_runs=len(runs), n_PE=int(len(c2)), n_gltX_genome=n_gltx_genome, span_gltX_RS18740=[int(sp1.min()), int(sp1.max())],
                              span_RS18740_MetRSL=[int(sp2.min()), int(sp2.max())],
                              genes={r.label: [int(r.start), int(r.end), r.strand] for r in cds.itertuples()}))
    x_ = pr[pr.species.str.startswith("Ruminococcus albus")]
    axe.scatter(x_.aaRS_median_TPM, x_.MetRSL_TPM, s=6, c=MV, lw=0, zorder=3)
    axe.set_xscale("log"); axe.set_yscale("log")
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    for a_ in (axe.xaxis, axe.yaxis):
        a_.set_major_locator(FixedLocator([100, 200, 400])); a_.set_minor_locator(NullLocator()); a_.set_minor_formatter(NullFormatter())
    axe.set_xticklabels(["100", "200", "400"], fontsize=FS_TINY); axe.set_yticklabels(["100", "200", "400"], fontsize=FS_TINY)
    lim = (min(x_.aaRS_median_TPM.min(), x_.MetRSL_TPM.min()) * 0.7, max(x_.aaRS_median_TPM.max(), x_.MetRSL_TPM.max()) * 1.4)
    axe.plot(lim, lim, color=AXIS, lw=0.5, zorder=1); axe.set_xlim(lim); axe.set_ylim(lim)
    axe.set_xlabel("aaRS median TPM", fontsize=FS_SMALL); axe.set_ylabel("MetRS-L TPM", fontsize=FS_SMALL)
    clean_ax(axe)
    # ONE definition: log TPM centred within each study; aaRS module without gltX (MetRS-L's operon partner), so neither
    # rho nor the partial rho given gltX can be driven by gltX itself. Leave-one-study-out with the same definition.
    sc_ = rob[rob.sample_set.str.startswith("all ") & rob.sample_set.str.contains("study-centred")].set_index("module")
    fr = rob[rob.sample_set.str.contains("as first reported")].set_index("module")      # BioProject-centred, cross-check only
    loo = rob[rob.sample_set.str.startswith("leave out study") & (rob.module == "aaRS_minus_gltX")]
    M_ = sc_.loc["aaRS_minus_gltX"]
    rr = dict(definition="Spearman rho; log TPM centred within study; aaRS module without gltX",
              rho=float(M_.rho_MetRSL_module), pct_all_expressed=float(M_.MetRSL_pct_all_expressed), n_module_genes=int(M_.n_module_genes),
              aaRS_LOO_median=float(M_.rho_aaRS_LOO_median), partial_given_gltX=float(M_.partial_rho_given_gltX),
              partial_pct_all_expressed=float(M_.partial_MetRSL_pct_all_expressed),
              loo_study=[float(loo.rho_MetRSL_module.min()), float(loo.rho_MetRSL_module.max())], n_loo=int(len(loo)),
              n_studies=int(M_.n_groups), n_expressed_genes=int(M_.n_expressed_genes),
              bioproject_centred_all_aaRS=float(fr.loc["all_aaRS", "rho_MetRSL_module"]))
    n_bp = int(x_.project.nunique()); n_expr = rr["n_expressed_genes"]
    rr["n_BioProjects"] = n_bp
    if int(fr.loc["all_aaRS", "n_groups"]) != n_bp:
        raise ValueError(f"BioProject count mismatch: per-run table {n_bp} vs robustness n_groups {fr.loc['all_aaRS', 'n_groups']}")
    if rr["n_loo"] != rr["n_studies"]:
        raise ValueError("leave-one-study-out rows do not match the number of studies")
    Re.num("h", "expression", dict(n_runs=int(len(x_)), ratio_median=float(ra.MetRSL_over_aaRS_median_median), over_gltX=float(ra.MetRSL_over_gltX_median),
                                  rho=rr))
    Re.check("h", "draft text: rho 0.80 without gltX (98.8th percentile of expressed genes); partial rho given gltX 0.56 (94th); "
            "leave-one-out 0.63-0.85", "draft text",
            f"{rr['rho']:.3f} ({rr['pct_all_expressed']}th); partial {rr['partial_given_gltX']:.3f} ({rr['partial_pct_all_expressed']}th); "
            f"LOO {rr['loo_study'][0]:.2f}-{rr['loo_study'][1]:.2f}",
            round(rr["rho"], 2) == 0.80 and rr["pct_all_expressed"] == 98.8 and round(rr["partial_given_gltX"], 2) == 0.56
            and round(rr["partial_pct_all_expressed"]) == 94 and [round(v, 2) for v in rr["loo_study"]] == [0.63, 0.85])
    # the R. albus 7 expression summary (runs, studies, ratios, rho, partial rho, leave-one-study-out) is in the legend
    plt.close(scratch)
