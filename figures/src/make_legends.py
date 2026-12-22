#!/usr/bin/env python3
"""Write ../LEGENDS.md, ../SOURCES.tsv and src/out/crosschecks.tsv from the per-figure registries in src/out/. Every number in a legend is read from src/out/numbers_<fig>.json (computed by the panel code from the source tables);
no number is typed here. Run after compose.py has drawn fig1-3 and ed1-5 (and ed6 with figstyle.NONP_3A).
Lettering of the Fig 1 A-F, Fig 2 A-H, Fig 3 A-E; ED1 trees, ED2 absence, ED3 Gln
decoding, ED4 no other candidate, ED5 MetRS-L expression and context, ED6 MetRS-L phylogeny and structure."""
import os, re, json, math
import pandas as pd
from figstyle import FIGDIR, OUTDIR, ED_NUM, ED_SPOTS, ED_SPOTS_Q, ED_SPOTS_1, NONP_3A, ceil_pp, TAXON_GENERA, r1

FIGS = ("fig1", "fig2", "fig3", "fig4", "ed1", "ed2", "ed3", "ed4", "ed5") + (("ed6",) if NONP_3A else ()) + (ED_SPOTS, ED_SPOTS_Q, ED_SPOTS_1)   # ED6 only with the no-NP Fig 3A; Fig 4 + spot EDs: replicate experiment (2026-12-17), first experiment last
N = {f: json.load(open(os.path.join(OUTDIR, f"numbers_{f}.json"))) for f in FIGS}
ED = {**ED_NUM, "decoding": 4, "nulls": 3}


def g(fig, panel, *keys):
    v = N[fig][panel]
    for k in keys:
        v = v[k]
    return v


def c(x):
    return f"{int(x):,}"


SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
CLADE_NAME = {"ATOall": "Atopobiaceae", "BACall": "Bacteriovoracaceae", "BUTall": "*Butyrivibrio*"}     # ED4B clade codes (panel labels)
WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
HQ1 = "high-quality species representatives"        # said once per caption, at its first 'high-quality' (no 'HQ' abbreviation:)


def ordn(x):
    """12 -> '12th', 63 -> '63rd' (ordinal of a rounded percentile)."""
    n = int(round(float(x)))
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def md_abbr(name):
    """'L. parvula' -> '*L. parvula*'; family names stay roman."""
    return f"*{name}*" if re.match(r"^[A-Z]\. [a-z]+$", name) else name


def md_species(s):
    """Italicise abbreviated species names inside a phrase: 'prey-independent (B. stolpii)' -> 'prey-independent (*B. stolpii*)'."""
    return re.sub(r"(?<![*\w])([A-Z]\. [a-z]+)(?![*\w])", r"*\1*", s)


def md_binomial(name):
    """'Ruminococcus albus 7' -> '*Ruminococcus albus* 7' (strain designation roman)."""
    m = re.match(r"^([A-Z][a-z]+ [a-z]+)(.*)$", name)
    return f"*{m.group(1)}*{m.group(2)}" if m else name


# genera named in the legends (GTDB r226; placeholder genera italic like any genus, GTDB convention); families and higher ranks roman
LEGEND_GENERA = tuple(TAXON_GENERA) + ("CAIMUX01", "JAFGKV01", "Colicola", "Lepagella", "Anaerobutyricum")
# bold, italic (flanking '*' as in CommonMark, so the footnote marks of 'call 91*' / '*91 genomes' are not taken for italics), code spans
# and link targets: left alone
_MD_KEEP = r"\*\*[^*\n]+?\*\*|(?<![\w*])\*(?=[^\s*])[^*\n]*?(?<=[^\s*])\*(?![\w*])|`[^`\n]+`|\]\([^)\n]*\)"
_MD_TAXON = (r"(?<![\w*/.\-])(?<!Candidatus\* )(?:[A-Z]\. [a-z]{3,}(?:_[A-Z])?|"
             + "|".join(sorted(LEGEND_GENERA, key=len, reverse=True)) + r")(?![\w*])")    # genus alone: a lowercase word after it may be prose


def md_taxa(txt):
    """Final pass over the legend text (typography pass 2026-12-09): genus names (placeholder genera included) and abbreviated binomials
    that reach it upright (registry strings, the panel map) in *italics*; text already bold, italic or in code is left alone.
    'Candidatus' italic, the name after it roman (ICNP). Full binomials are written italic where they are typed; a Latin genus that this
    pass italicises in front of a lowercase word is printed for review (it may be an upright binomial). Raises if an upright one remains
    (a genus missing from LEGEND_GENERA is not caught; keep the list)."""
    parts = re.split(f"({_MD_KEEP})", txt)
    out = "".join(p_ if i % 2 else re.sub(_MD_TAXON, lambda m: f"*{m.group(0)}*", p_.replace("Candidatus ", "*Candidatus* "))
                  for i, p_ in enumerate(parts))
    for i, p_ in enumerate(parts):
        for m in ([] if i % 2 else re.finditer(_MD_TAXON, p_)):
            if not re.search(r"\d|\. ", m.group(0)) and re.match(r" [a-z]{3,}", p_[m.end():]):
                print(f"md_taxa: check '{m.group(0)}{p_[m.end():m.end() + 20]}...' (genus before a lowercase word; binomial?)")
    left = [m.group(0) for i, p_ in enumerate(re.split(f"({_MD_KEEP})", out)) if not i % 2 for m in re.finditer(_MD_TAXON, p_)]
    if left:
        raise ValueError(f"md_taxa: upright taxon names remain: {left[:5]}")
    return out


def _and(items, conj="and"):
    """['a', 'b'] -> 'a and b'; ['a', 'b', 'c'] -> 'a, b, and c' (serial comma,; conj='or': 'a, b, or c')."""
    items = list(items)
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} {conj} {items[1]}"
    return ", ".join(items[:-1]) + f", {conj} " + items[-1]


def p(x):
    x = float(x)
    if x == 0.0:
        return "p < 1 × 10⁻³⁰⁰ (underflow)"
    if x < 1e-3:
        m, e = f"{x:.1e}".split("e")
        return f"p = {m} × 10{str(int(e)).translate(SUP)}"
    return f"p = {x:.2g}"


L = []
A = L.append
MOVED = {}            # 2026-12-21 restructure: paragraphs written under another figure than the code that computes them (slot -> texts)


def AM(slot, text):
    MOVED.setdefault(slot, []).append(text)


def SPB(label):
    """Display name of the NP-ligase leaf 'Spb40'."""
    return re.sub(r"\bSpb40\b(?!-like)", "Spb40-like", str(label))


def SLOT(slot):
    L.append(f"\x00SLOT {slot}\x00")


n_ed = sum(f.startswith("ed") for f in FIGS)
A(f"# Figure legends: Gln-tRNA paper (Figs 1–4, Figs S1–S{n_ed})\n")
A("> Generated by `src/make_legends.py` from `src/out/numbers_*.json`; every number "
  "below was computed by the panel code from the source tables listed in `SOURCES.tsv`. Do not edit numbers by hand: re-run "
  f"`make_all.sh`. Credits: GTDB r226; AlphaFold3 (the *B. fibrisolvens* D1 MetRS-L model, full MSA, no templates; Fig. 3C,D"
  + (f", Fig. S{ED['phylogeny']}D" if NONP_3A else "") + f"); ESMFold2 (Biohub; Figs. S{ED['absence']}B, S{ED['nulls']}F,G); AlphaFold2 via ColabFold (*L. parvula* MetRS-L "
  "model behind the domain mapping of Fig. 3B and the pocket mapping of Fig. 3E); proto-tools (Merchant et al. 2026); T-box scan: Rfam RF00230 cmsearch of all MetRS-L carriers ("
  f"Fig. 2H, Fig. S{ED['metrsl']}F,G); TBDB; Gutiérrez-Preciado et al. 2009 *MMBR* (prior T-box reading, Fig. 2H); Morais et al. 2026 *Nat Microbiol* "
  f"(public proteomics; Fig. 1E, Figs. S{ED['decoding']}E and S{ED['metrsl']}A). PDB entries, alignment, tree, search, and "
  "statistics software are cited in Methods.\n")

# ================================================================ Fig 1
d = g("ed2", "e", "all"); ds = g("ed2", "e", "strict"); ct = g("ed2", "e", "corrected_total"); sr1 = g("ed2", "e", "single_estimated_real")
dr = g("ed2", "e", "all_raw_flag"); ctr = g("ed2", "e", "corrected_total_raw_flag")
aw, am = g("ed2", "e", "artifact_rate_without"), g("ed2", "e", "artifact_rate_with")
A("## Figure 1 | Both canonical routes to Gln-tRNA^Gln have been lost repeatedly across bacteria\n")
q1 = g("fig1", "a", "chaliotis_quote")
A(f"**A**, The two known routes to Gln-tRNA^Gln: direct glutaminylation by GlnRS, and indirect charging of tRNA^Gln with Glu by a "
  f"non-discriminating GluRS (ND-GluRS) followed by transamidation by GatCAB (bacteria) or GatDE (archaea). Bottom: "
  f"{c(g('fig1', 'a', 'n_routeless_HQ'))} GTDB {HQ1} carry neither route (route-less, this study). The textbook rule "
  f"({q1['source'].replace('NAR', '*NAR*')}): “{q1['text']}”\n")
rc = g("fig1", "b", "ring_counts"); gd1 = g("fig1", "b", "gatde_like"); nrl = g("fig1", "b", "n_routeless_tips")
A(f"**B**, GTDB r226 bac120 species tree ({c(g('fig1', 'b', 'n_tips'))} species representatives; ladderized). Ring: route status ("
  f"NCBIfam/Pfam calls; the routes_fig1b, GatB cross-hits dropped): GatCAB {c(rc['GatCAB'])}, GlnRS {c(rc['GlnRS'])}, GlnRS + GatCAB "
  f"{c(rc['both'])}, "
  + (f"archaeal-type GatDE-like pair as the only call {c(rc['GatDE'])}*" if rc['GatDE'] == gd1['only_call'] else
     f"GatDE or a GatDE-like pair {c(rc['GatDE'])}") + f", no call {c(rc['unknown'])} (not high-quality or not verified). Magenta ticks: the "
  f"{c(nrl)} verified route-less high-quality species. Grey arcs: phyla (labelled where the label fits; a phylum whose arc is too short is named "
  f"with its family call-out); call-outs: the {len(g('fig1', 'b', 'families_labelled'))} families with the most route-less species "
  f"(route-less species in brackets). The loss clades are counted in C. Scale bar, substitutions per site. "
  f"*{gd1['only_call']} bacterial genomes ({gd1['only_call_HQ']} high-quality, {gd1['only_call_isolates']} isolates) whose only route call is an "
  f"adjacent archaeal-type gatD/gatE-like pair ({c(gd1['any_call'])} bacterial genomes carry the pair); if it is non-functional, route-less high-quality species "
  f"≤ {gd1['routeless_upper_bound']}, so {c(nrl)} is conservative.\n")
AM("ed1:C", f"**C**, Route-less high-quality species per family (bars; dark-grey inner bars: audited cultured isolates), labelled route-less/all high-quality species of "
  f"the family; phylum rows give route-less of all high-quality species (%). Bacteria only (the {c(g('ed1', 'c', 'HQ_archaea'))} archaeal high-quality "
  f"representatives use GatDE and are excluded): overall {c(g('ed1', 'c', 'routeless_HQ'))} of {c(g('ed1', 'c', 'HQ'))} high-quality bacterial "
  f"species representatives ({g('ed1', 'c', 'frac_routeless_HQ_pct')}%; "
  + (lambda un: f"{sum(un.values())} of them have an unresolved route call: " + ", ".join(
      f"{v} {dict(unknown_control_failed='with a failed positive control', unknown_not_verified='not verified').get(k, k.replace('_', ' '))}"
      for k, v in un.items()))({k: v for k, v in g('ed1', 'c', 'HQ_bacteria_by_route').items() if not k.startswith(('routeless', 'bearing'))})
  + "), "
  f"{g('ed1', 'c', 'routeless_isolates')} cultured isolates ({g('ed1', 'c', 'routeless_isolates_raw_flag')} genomes with GTDB "
  f"ncbi_genome_category 'none', the raw isolate flag; the other, {', '.join(g('ed1', 'c', 'routeless_flagged_uncultured'))}, is "
  f"uncultured), {g('ed1', 'c', 'n_phyla_with_routeless')} phyla, {g('ed1', 'c', 'n_families_with_routeless')} families; the "
  f"{g('ed1', 'c', 'other_families')[0]} families not shown hold {g('ed1', 'c', 'other_families')[1]} route-less species.\n")
t1c = g("fig1", "c", "tiers")
if [t1c["isolate"], t1c["multi"], t1c["single"]] != [d["isolate"], d["multi"], d["single"]]:
    raise ValueError("Fig 1C: the stacked-bar tiers differ from the loss-clade tiers of the estimate (Fig S2E)")
A(f"**C**, The {t1c['total']} loss clades (maximal Dollo clades of route-less high-quality species on the tree in B; recomputed with the "
  f"algorithm, identical to the table) by evidence: with a cultured route-less isolate ({t1c['isolate']}; "
  f"{g('fig1', 'b', 'clades_with_axenic_or_prey_independent_isolate')} of them with an axenic or prey-independent culture), ≥2 route-less "
  f"genomes without one ({t1c['multi']}), a single route-less MAG ({t1c['single']}). Single-MAG clades include assembly artefacts; their "
  f"artefact-corrected count, with its sensitivity analysis: Fig. S{ED['absence']}E. Route-less species per family: Fig. S{ED['trees']}C; "
  f"clade-level trees: Fig. S{ED['trees']}A,B.\n")
stt = g("ed2", "e", "stratified")
if round(d["isolate"] + d["multi"] + sr1["estimate"], 1) != round(ct["estimate"], 1):
    raise ValueError("Fig S2E: reliable clades + estimated real single-MAG clades != the corrected total")
AM("ed2:E", f"**E**, Artefact-corrected count of independent losses. The {d['total']} loss clades of Fig. 1C (maximal Dollo clades of route-less "
  f"high-quality species on the tree of Fig. 1B), by confidence (each square is one clade): with a cultured route-less isolate ({d['isolate']}; "
  f"{g('fig1', 'b', 'clades_with_axenic_or_prey_independent_isolate')} of them with an axenic or prey-independent culture), ≥2 route-less "
  f"genomes without one ({d['multi']}), single MAG ({d['single']}). The single-MAG squares are split into ≈{sr1['squares']} estimated real "
  f"({sr1['estimate']:.1f}; Clopper–Pearson {sr1['lo']:.1f}–{sr1['hi']:.1f}) and ≈{sr1['artefact_squares']} expected assembly artefacts. The "
  f"split is a count estimate, not an assignment of particular clades: which single-MAG squares are drawn as real is arbitrary. Bracket: "
  f"≈{ct['estimate']:.0f} estimated independent losses (Clopper–Pearson {ct['lo']:.0f}–{ct['hi']:.0f}), the {d['isolate'] + d['multi']} "
  f"reliable clades (cultured isolate or ≥2 route-less genomes) plus the estimated real single-MAG clades. The estimate weights the "
  f"{g('ed2', 'e', 'single_without_MetRSL')} single-MAG clades without and {g('ed2', 'e', 'single_with_MetRSL')} with MetRS-L by "
  f"(1 − artefact rate) from the conspecific test (Fig. 2E; {aw[0]}/{aw[1]} and {am[0]}/{am[1]} species "
  f"artefacts), assuming singletons share those rates (a first-order correction; the "
  f"assumption itself is untested, hence the sensitivity analysis). Sensitivity: each singleton takes the artefact rate of its own stratum "
  f"within its MetRS-L class, and strata with fewer than {g('ed2', 'e', 'min_species_per_stratum')} conspecific species use the pooled "
  f"rate. By phylum ≈{stt['phylum']['estimate']:.1f} ({stt['phylum']['singletons_own_stratum']} of {d['single']} singletons in a stratum "
  f"with its own rate); by CheckM2 completeness (<90, 90–95, ≥95%; all genomes are high-quality, so <90% is empty) "
  f"≈{stt['CheckM2 completeness']['estimate']:.1f}; finer completeness bins (<93, 93–96, ≥96%) "
  f"≈{stt['CheckM2 completeness, finer bins']['estimate']:.1f}; leaving out one phylum's conspecific species at a time "
  f"{stt['leave-one-phylum-out']['range'][0]:.1f}–{stt['leave-one-phylum-out']['range'][1]:.1f} (extremes: "
  f"{stt['leave-one-phylum-out']['min_at'].replace('p__', '')}, {stt['leave-one-phylum-out']['max_at'].replace('p__', '')} left out); "
  f"overall {stt['sensitivity_range'][0]:.1f}–{stt['sensitivity_range'][1]:.1f}. The MetRS-L split is the assumption that matters: one "
  f"pooled rate ({stt['no MetRS-L split']['rate']}) would give ≈{stt['no MetRS-L split']['estimate']:.0f}. Strict call subset: "
  f"{ds['total']} loss clades ({ds['isolate']} / {ds['multi']} / {ds['single']}). With the raw NCBI 'isolate' flag: {dr['isolate']} with a "
  f"cultured isolate, {dr['isolate'] + dr['multi']} reliable, ≈{ctr['estimate']:.1f} estimated (Clopper–Pearson {ctr['lo']:.0f}–"
  f"{ctr['hi']:.0f}) of {dr['total']}; the audit moves "
  + ", ".join(f"the {x['family'].replace('f__', '')} clade ({x['example']}; {'with' if x['mL_routeless'] >= 0.5 else 'without'} MetRS-L)"
              for x in g("ed2", "e", "moved_to_single")) + " to the single-MAG tier. Clade-level trees for the Atopobiaceae, "
  f"Bacteriovoracia, and *Butyrivibrio* losses: Fig. S{ED['trees']}.\n")
lo = g("fig1", "d", "loci")
A(f"**D**, Clean deletions: the *A. minutum* gatBAC locus vs *A. deltae*, and the *B. fibrisolvens_C* glnS locus vs *B. fibrisolvens* D1; "
  f"grey bands link DIAMOND homologs of the flanking genes ({_and([str(x['n_flank_hits']) for x in lo])} linked genes); "
  + ("no gene occupies either slot" if all(x['slot_genes'] == 0 for x in lo) else
     f"{lo[0]['slot_genes']} and {lo[1]['slot_genes']} genes occupy the slots") + ".\n")

pr = g("fig1", "e"); po = pr["per_organism"]; rdo = pr["readout"]; qi = pr["genome_Qinv"]
NAMES = {"bfib": "*B. fibrisolvens* DSM 3071 (route-less)", "mels": "*M. elsdenii* DSM 20460", "prum": "*P. ruminicola* ATCC 19189",
         "ehalU": "*E.* (*Anaerobutyricum*) *hallii* DSM 3353", "ehal": "*E. hallii* (study EH1 DB)"}
SHORT = {"bfib": "*B. fibrisolvens*", "mels": "*M. elsdenii*", "prum": "*P. ruminicola*", "ehalU": "*E. hallii*", "ehal": "*E. hallii* (EH1 DB)"}
pct = lambda v: f"{100 * v:.2f}%"
pps = lambda v: f"{100 * v:+.2f}".replace("-", "−")
qa = rdo["Q_any"]
VW = {"excluded": lambda v: f"excess above {pct(v['mde'])} (absolute) is excluded at 95%",
      "excess": lambda v: f"the lower 95% bound is above 0 ({pps(v['ci'][0])} pp): an excess, to be examined before any interpretation",
      "tie": lambda v: f"the upper 95% bound equals the MDE ({pct(v['mde'])}) at the table's precision, so the strict pre-registered inequality "
                       f"cannot be decided from the rounded table",
      "not met": lambda v: f"the exclusion is not met (upper bound {pct(v['ci'][1])} > MDE {pct(v['mde'])})"}
VNAME = {"primary": "pooled controls", "controls without E. hallii": "the two controls without *E. hallii*",
         "E. hallii with the study's EH1-only DB": "*E. hallii* searched with the study's EH1-only database"}


def crit_txt(v, key):
    marg = v["mde"] - v["ci"][1]
    mcx = (pr.get("verdict_mc") or {}).get(key)
    mcs = f"; met in {mcx['met']} of {mcx['n']} further bootstrap seeds of B = {c(mcx['B'])}" if mcx else ""
    if v["verdict"] == "excluded":
        if marg < 0.05 * v["mde"]:
            return (f"met but borderline (upper bound {100 * v['ci'][1]:.3f}% vs MDE {100 * v['mde']:.3f}%, a margin of {100 * marg:.4f} percentage "
                    f"points{mcs})")
        return f"met (excess above {pct(v['mde'])} excluded{mcs})"
    if v["verdict"] == "not met":
        return f"not met (upper bound {100 * v['ci'][1]:.3f}% > MDE {100 * v['mde']:.3f}%{mcs})"
    return VW[v["verdict"]](v)


def bound_txt():
    ub = pr["upper_bounds"]; bg = pr["background_Q_any_all_strains"]; var = pr.get("variants") or {}
    t = (f"Excess Glu at Gln codons is ≤ {ceil_pp(ub['all'])} pp (all Gln) / {ceil_pp(ub['CAG'])} pp (CAG) in the primary analysis"
         + (f", and ≤ {ceil_pp(max(v['any']['hi'] for v in var.values()))} / {ceil_pp(max(v['CAG']['hi'] for v in var.values()))} pp across all "
            f"{len(var)} variants (maxima {100 * max(v['any']['hi'] for v in var.values()):.3f} / "
            f"{100 * max(v['CAG']['hi'] for v in var.values()):.3f} pp)" if var else "")
         + f", against a +0.984 (chemical deamidation) background of {100 * bg[0]:.2f}–{100 * bg[1]:.2f}% in all {len(po)} strains. ")
    notmet = [k for k, v in var.items() if not v["any"]["met"]]
    nice = lambda k: f"{VNAME.get(k.split(' | ')[0], k.split(' | ')[0])}, {'all-PSM view' if k.endswith('| all') else 'single-site view'}"
    t += (f"The pre-registered criterion (upper 95% bound < MDE{'; formal verdicts from the unrounded table' if pr.get('verdict_source') == 'unrounded verdict table' else ''}) "
          f"is {crit_txt(qa, 'E_any')} for all Gln and {crit_txt(rdo['Q_CAG'], 'E_CAG')} at CAG"
          + (f"; across the variants it is met for all Gln in {len(var) - len(notmet)} of {len(var)} and not met in {len(notmet)} ("
             + "; ".join(nice(k) for k in notmet) + ")" if var and notmet else "")
          + ". In short, the pre-registered exclusion is " + ("met (borderline)" if (qa["verdict"] == "excluded" and qa["mde"] - qa["ci"][1] < 0.05 * qa["mde"])
                                                            else ("met" if qa["verdict"] == "excluded" else "not met"))
          + " for all Gln and " + ("met" if rdo["Q_CAG"]["verdict"] == "excluded" else "not met") + " at CAG"
          + f". For comparison, the route-bearing controls themselves span {100 * pr['control_range']['Q_CAG'][0]:.2f}–"
          f"{100 * pr['control_range']['Q_CAG'][1]:.2f}% at CAG and {100 * pr['control_range']['Q_any'][0]:.2f}–"
          f"{100 * pr['control_range']['Q_any'][1]:.2f}% over all Gln"
          + (f", and *B. fibrisolvens* lies {pr['control_range_L1']['any']['position']} over all Gln and {pr['control_range_L1']['CAG']['position']} at "
             f"CAG ({100 * po['bfib']['Q_CAG']['frac']:.2f}%, "
             f"{100 * ((pr['control_range_L1']['CAG']['routeless'] or po['bfib']['Q_CAG']['frac']) - pr['control_range_L1']['CAG']['max']):.3f} pp above the "
             f"top control)" if pr.get("control_range_L1") and pr['control_range_L1']['CAG']['position'].startswith('above') else
             (f", and *B. fibrisolvens* lies {pr['control_range_L1']['any']['position']} over all Gln and {pr['control_range_L1']['CAG']['position']} at CAG"
              if pr.get("control_range_L1") else "")) + ".")
    return t


def kfu_txt():
    kf = pr.get("K_CAA_followup")
    if not kf:
        return ", and whether these sites are sequence variants is under check"
    return (f". The excess is confined to {kf['high_sites']} sites (n ≥ 2 observations, K-fraction ≥ 0.5; {kf['high_events']}/{kf['events']} events). "
            f"The genomes encode Gln (CAA) there ({kf['aligned_CAA']}/{kf['n_sites']} sites alignable in both *B. fibrisolvens* genomes; "
            f"{kf['unaligned']} unaligned). The MS1 mass is real ({kf['K_psms_ms1_mono']}/{kf['K_psms']} K-form PSMs with the monoisotopic peak, median "
            f"{kf['K_psms_median_abs_ppm']:.2f} ppm) but not localisable (ion-trap CID; {kf['K_psms_other_mods']}/{kf['K_psms']} PSMs carry another "
            f"modification, i.e. composite shifts). {len(kf['natural_QK_peptides'])} site{'s are' if len(kf['natural_QK_peptides']) != 1 else ' is'} a "
            f"natural Q/K difference in another *B. fibrisolvens* strain (UniProt). This points to culture sequence or assignment differences, not "
            f"decoding. Post hoc residual after dropping those sites {pps(kf['posthoc_diff'])} pp (CI {pps(kf['posthoc_ci'][0])} to "
            f"{pps(kf['posthoc_ci'][1])})")


GM = pr["glmer_site_AGQ10"]; GTB = GM.get("table") or {}
_o = lambda k, d_="rep+slice": (f"{GTB[k][d_]['OR']:.2f} ({GTB[k][d_]['ci'][0]:.2f}–{GTB[k][d_]['ci'][1]:.2f})"
                                if k in GTB and d_ in GTB[k] else "n/a")


def glmm_e_txt():
    """Adjusted check, E-form (Glu) outcomes (Fig. 1E); the Q->K and Asn outcomes go to the Gln-decoding supplementary panel."""
    if GM.get("partial") or not GTB:
        t = (f"Adjusted check (lme4 glmer{', partial: the job is still running' if GM.get('partial') else ''}): declared site-intercept AGQ-10 model OR "
             f"{GM['OR']:.2f} (95% CI {GM['ci'][0]:.2f}–{GM['ci'][1]:.2f})" + (", uninformative" if GM.get("uninformative") else ""))
        if GM.get("rep_slice"):
            t += f"; replicate + slice model OR {GM['rep_slice'][0]:.2f} ({GM['rep_slice'][1]:.2f}–{GM['rep_slice'][2]:.2f})"
        return t + ". "
    site_q = [(k, d_) for k, v in GTB.items() if k.startswith(("E_", "K_")) for d_ in ("site_AGQ10", "site+rep+slice") if d_ in v]
    uninf = all(GTB[k][d_]["uninformative"] for k, d_ in site_q)
    folds = [GTB[k][d_]["fold"] for k, d_ in site_q]
    return (f"Adjusted check (lme4 glmer, binomial; *B. fibrisolvens* vs pooled controls): the declared site-intercept model (adaptive "
            f"Gauss–Hermite, 10 points) gives E-form OR {_o('E_all', 'site_AGQ10')} over all Gln, and "
            + (f"all site-random-effect models for Gln outcomes are uninformative (every 95% CI spans more than 5-fold; the narrowest "
               f"{math.floor(10 * min(folds)) / 10:.1f}-fold)" if uninf else "not every site-random-effect model is uninformative")
            + f"; the replicate + slice model, which ignores site clustering, gives E-form OR {_o('E_all')} (all Gln) and {_o('E_CAG')} (CAG). ")


def qxn_txt():
    q = pr.get("QxN")
    if not q:
        return ""
    sb = q["site_bootstrap"]; a, ac, gc, cc = sb["all_crude"], sb["all_context"], sb["CAG_context"], sb["CAA_context"]
    mde_all, mde_cag = rdo["Q_any"]["mde"], rdo["Q_CAG"]["mde"]
    spr_all = 100 * (pr["control_range"]["Q_any"][1] - pr["control_range"]["Q_any"][0])
    spr_cag = 100 * (pr["control_range"]["Q_CAG"][1] - pr["control_range"]["Q_CAG"][0])
    f2 = lambda v: f"{v['ratio']:.2f}, 95% CI {v['ci'][0]:.2f}–{v['ci'][1]:.2f}"
    caa_none = cc["excess_pp"] <= 0 or not cc["sig"]
    ub_below = ac["excess_ci"][1] < 100 * mde_all and gc["excess_ci"][1] < 100 * mde_cag      # compare upper bounds, not point estimates
    t = (f"Relative to each strain's own Asn deamidation, *B. fibrisolvens* shows at most a small Gln-specific excess of the +0.984 Da form: it is "
         + ("not significant" if not a["sig"] else "significant") + f" crude (ratio of ORs {f2(a)}; site bootstrap, B = {c(a['B'])}) and "
         + ("significant only" if (ac["sig"] and not a["sig"]) else ("significant" if ac["sig"] else "not significant")) + " after n+1-context "
         f"standardisation ({f2(ac)}; implied {pps(ac['excess_pp'] / 100)} pp at all Gln and {pps(gc['excess_pp'] / 100)} pp at CAG"
         + ("; none at CAA" if caa_none else f"; {pps(cc['excess_pp'] / 100)} pp at CAA") + "). "
         + ("The context-standardised excess is significant but small. " if ac["sig"] else "")
         + f"Its upper 95% bounds ({pps(ac['excess_ci'][1] / 100)} pp all Gln, {pps(gc['excess_ci'][1] / 100)} pp CAG) "
         + ("are below" if ub_below else "exceed") + f" the pre-registered MDE ({100 * mde_all:.2f}% all Gln, {100 * mde_cag:.2f}% CAG)"
         + ("" if ub_below else ", so an excess of that size is not excluded by this contrast")
         + f"; the point estimates are comparable to the spread between the route-bearing controls ({spr_all:.2f} pp over all Gln, "
         f"{spr_cag:.2f} pp at CAG)")
    gr = q.get("glmm_rep_slice") or {}
    if gr.get("all_crude") and gr.get("all_context"):
        t += (f"; the GLMM replicate + slice fits, which ignore site clustering, give {gr['all_crude']['ratio']:.2f} "
              f"({gr['all_crude']['ci'][0]:.2f}–{gr['all_crude']['ci'][1]:.2f}) crude and {gr['all_context']['ratio']:.2f} "
              f"({gr['all_context']['ci'][0]:.2f}–{gr['all_context']['ci'][1]:.2f}) context-adjusted")
    gs = q.get("glmm_site") or {}
    if gs.get("all_crude") and gs.get("all_context"):
        uninf = all(v["uninformative"] for v in gs.values()); sing = all(v["singular"] for v in gs.values())
        verb = " are singular and uninformative" if (uninf and sing) else (" are uninformative" if uninf else " give")
        sc, sx = gs["all_crude"], gs["all_context"]
        t += (f"; site-intercept GLMMs (separate Gln and Asn site variances){verb} ({sc['ratio']:.2f}, 95% CI {sc['ci'][0]:.2f}–{sc['ci'][1]:.2f} "
              f"crude; {sx['ratio']:.2f}, 95% CI {sx['ci'][0]:.2f}–{sx['ci'][1]:.2f} context-adjusted)")
    return t + ". "


ep = pr["excess_primary"]                                # Fig 1E right (2026-12-21): the primary analysis only, all Gln / CAA / CAG
if list(ep) != ["All Gln", "CAA", "CAG"]:
    raise ValueError(f"Fig 1E: unexpected right-plot rows {list(ep)}")
for k_, r_ in (("All Gln", "Q_any"), ("CAA", "Q_CAA"), ("CAG", "Q_CAG")):
    if ep[k_]["diff"] != rdo[r_]["diff"] or ep[k_]["ci"] != rdo[r_]["ci"]:
        raise ValueError(f"Fig 1E: the drawn {k_} row differs from the registered readout {r_}")
qn = pr["Q_over_N_range"]
ctrl_txt = "the pooled route-bearing controls" if pr["stage"] == "final" else NAMES.get(rdo["control"], rdo["control"])
A(f"**E**, " + ("PILOT DATA (" + pr.get("badge", "").replace("PILOT: ", "") + "; the panel switches to the final tables automatically). "
                if pr["stage"] == "pilot" else "")
  + f"Proteomic analysis argues against widespread substitution of Glu for Gln *in vivo*. Re-analysis of public pure-culture proteomes (Morais et al. 2026 *Nat Microbiol*, "
  f"PRIDE PXD072222). Left: per organism, the share of Gln observations with a +0.984 Da shift (deamidation or Glu) at CAA (open) and CAG "
  f"(filled) codons, Wilson 95% intervals over residue observations; magenta, the route-less strain; blue, route-bearing controls. Sage search with Q→K (+0.036 Da) as a "
  f"variable modification (fully tryptic), all PSMs at 1% spectrum and peptide FDR, ±2 ppm of the per-file mass-error centre, peptides < 2 kDa "
  f"(removes ¹³C isotope-error misassignments). "
  + "; ".join(f"{NAMES.get(t, t)}: CAA {pct(o['Q_CAA']['frac'])} (n = {c(o['Q_CAA']['n'])}), CAG {pct(o['Q_CAG']['frac'])} "
              f"(n = {c(o['Q_CAG']['n'])})" for t, o in po.items()) + ". "
  f"+0.984 Da is isobaric between a Glu at a Gln codon and chemical deamidation, so the readout is the excess over matched controls. Right: "
  f"the primary analysis, the excess in *B. fibrisolvens* over the pooled route-bearing controls (Search 2, all PSMs), with site-bootstrap "
  f"95% intervals, for all Gln, CAA, and CAG codons; the line marks zero. The six pre-registered variants are in Fig. S{ED['decoding']}F. "
  f"Primary analysis, *B. fibrisolvens* − {ctrl_txt}, all Gln sites: Δ = {pps(qa['diff'])} percentage points "
  f"(site-bootstrap 95% CI {pps(qa['ci'][0])} to {pps(qa['ci'][1])}; minimum detectable excess (MDE, 2.8 × bootstrap SE) {pct(qa['mde'])}). "
  + bound_txt() + " " + qxn_txt()
  + f"CAG Δ {pps(rdo['Q_CAG']['diff'])} pp (95% CI {pps(rdo['Q_CAG']['ci'][0])} to {pps(rdo['Q_CAG']['ci'][1])}; MDE {pct(rdo['Q_CAG']['mde'])}): "
  f"{VW[rdo['Q_CAG']['verdict']](rdo['Q_CAG'])}; CAA Δ {pps(rdo['Q_CAA']['diff'])} pp (95% CI {pps(rdo['Q_CAA']['ci'][0])} to "
  f"{pps(rdo['Q_CAA']['ci'][1])}; MDE {pct(rdo['Q_CAA']['mde'])}; few sites): "
  f"{VW[rdo['Q_CAA']['verdict']](rdo['Q_CAA'])}. Gln carries +0.984 at {min(qn):.3f}–{max(qn):.3f} of the Asn rate per strain (about a "
  f"twentieth), as expected for chemical deamidation; the Asn deamidation and Q→K (+0.036 Da) readouts are in Fig. S"
  f"{ED['decoding']}E. "
  + (glmm_e_txt() if pr.get("glmer_site_AGQ10") else ("Adjusted GLMM check: pending. " if pr["stage"] == "final" else ""))
  + ("".join(f"Sensitivity, {VNAME.get(k, k)}: " + ("pending. " if v is None else f"Δ {pps(v['diff'])} pp (95% CI {pps(v['ci'][0])} to "
                                                    f"{pps(v['ci'][1])}), MDE {pct(v['mde'])}: {VW[v['verdict']](v)}. ")
             for k, v in pr.get("sensitivity", {}).items()))
  + (((f"*E. hallii*: the study's search FASTA is the EH1 isolate proteome, but the culture matches DSM 3353 better (competitive search: "
        f"{c(pr['ehal_strain_check']['ALT_only'][0])} PSMs only in DSM 3353 vs {c(pr['ehal_strain_check']['study_only'][0])} only in EH1)"
        if pr.get("ehal_strain_check") else "*E. hallii*: the study's search FASTA is the EH1 isolate proteome, but the culture matches DSM 3353 "
        "better (competitive search)")
       + ", so the primary *E. hallii* search uses a union database (EH1 + DSM 3353, GCF_000173975.1); the EH1-only database and dropping "
       "*E. hallii* are the sensitivity analyses. ") if pr["stage"] == "final" else "")
  + f"Genomes agree: CAA/CAG are kept at Gln-invariant columns in route-less lineages ({qi['routeless'][0]:.3f}–{qi['routeless'][1]:.3f}) as in "
  f"route-bearing ones ({qi['bearing'][0]:.3f}–{qi['bearing'][1]:.3f}; Fig. S{ED['decoding']}A). Pipeline positive controls, "
  f"fraction modified per strain (Met oxidation, N-terminal pyroGlu of N-terminal Gln, protein N-terminal acetylation)"
  + (": " + "; ".join(f"{SHORT.get(k, k)} {v['Met_oxidised_frac']:.2f}, {v['pyroGlu_frac']:.2f}, {v['Nterm_acetyl_frac']:.3f}"
                       for k, v in pr["poscontrols"].items())
     if pr.get("poscontrols") else "")
  + ".\n")

ia = g("ed1", "c", "isolate_audit"); un = ia["uncultured"]
A("\nMethods note (cultured isolates; applies to all figures). A route-less genome counts as a cultured isolate only if the isolate "
  f"audit (2026-11-28; BioSample, culture-collection, and literature evidence per genome) tiers it cultured (documented "
  f"{ia['tiers'].get('cultured_documented', 0)}, inferred {ia['tiers'].get('cultured_inferred', 0)}). GTDB's NCBI genome category 'none' (the raw "
  f"'isolate' flag, i.e. not a MAG or SAG) is not enough: it also admits "
  + "; ".join(f"*{u['gtdb_species']}* ({u['acc']}; NCBI: {u['ncbi_organism']}), an uncultured symbiont assembled from the {u['isolation_source']} of "
              f"*{u['host']}*" for u in un)
  + f". The audit covers all {ia['genomes']} route-less genomes that carry the raw flag in the census ({ia['census']}) or belong to the study set "
  f"({ia['study_set']}; {ia['both']} in both): {sum(ia['culture_modes'].values())} cultured ("
  + ", ".join(f"{v} {md_species(k)}" for k, v in ia["culture_modes"].items()) + f") and {len(un)} uncultured. Every cultured route-less genome carries "
  f"MetRS-L ({ia['cultured_with_MetRSL'][0]}/{ia['cultured_with_MetRSL'][1]} genomes, uniform re-search; {ia['strains_with_MetRSL'][0]}/"
  f"{ia['strains_with_MetRSL'][1]} independent strains)" + ("; the uncultured one does not" if un and not any(u["metrsl_uniform"] for u in un) else "")
  + f". Route-bearing genomes are not audited. Route-less isolate counts, loss-clade tiers, and the reliable-clade set (Fig. 1C, Fig. 2A–C, E; "
  f"Figs. S{ED['trees']}C, S{ED['absence']}E, and S{ED['metrsl']}E) use the audited definition; route-less vs route-bearing comparisons keep the raw "
  f"flag on both sides and call those genomes 'non-MAG' (Fig. 2D; Figs. S{ED['trees']}, S{ED['absence']}C, and S{ED['metrsl']}B). In "
  f"Fig. S{ED['trees']} the non-MAG column is the raw flag; every route-less genome marked there is an audited cultured isolate.\n")

# ================================================================ Fig 2
tb = g("fig2", "c", "two_by_two"); rel, sgl = tb["reliable loss clades"], tb["single-MAG clades"]
bu = g("fig2", "b", "metrsl_union"); bo = g("fig2", "b", "best_other_gained"); ctl = g("fig2", "b", "controls")
se, sr = g("fig2", "b", "sensitivity"), g("fig2", "b", "subfamily_rank_gained")
dd = g("fig2", "d")


def _scan_delta():
    """Values shown in 2B that differ between the raw-flag and the audited run (computed, not typed)."""
    out = []
    lr, la = g("fig2", "b", "lost_control_families_raw_flag"), g("fig2", "b", "lost_control_families")
    out += [f"{k} as clustered {lr[k][0]}:{lr[k][1]} → {la[k][0]}:{la[k][1]}" for k in la if lr[k] != la[k]]
    cr, ca_ = g("fig2", "b", "controls_raw_flag"), g("fig2", "b", "controls")
    out += [f"{k} union {cr[k]['n10']}:{cr[k]['n01']} → {ca_[k]['n10']}:{ca_[k]['n01']}" for k in ca_ if (cr[k]['n10'], cr[k]['n01']) != (ca_[k]['n10'], ca_[k]['n01'])]
    dz = g("fig2", "b", "dropped_clades")
    return ("Relative to the raw-flag run, the only shown values that change are " + "; ".join(out) + " (the demoted "
            + ", ".join(f"{x['family'].replace('f__', '')} clade, {x['example']}" for x in dz) + ", lacks GlnRS against a GlnRS-carrying sister)."
            if out else "No shown value changes relative to the raw-flag run.")


A("\n## Figure 2 | Comparative genomics points to one gene, a MetRS-like class I paralog (MetRS-L), on which losses of either route converge, and maps its distribution and genomic context\n")
A(f"**A**, Design: per gene family and reliable loss clade ({g('fig2', 'a', 'reliable_clades')} clades with a cultured isolate or ≥2 route-less "
  f"genomes; {g('fig2', 'a', 'reliable_clades_raw_flag')} with the raw flag), presence (≥50% of genomes) in the clade vs its nearest "
  f"route-bearing sister; discordant clades enter a two-sided sign test; {g('fig2', 'a', 'single_clades')} single-MAG clades analysed "
  f"separately.\n")
marg = math.log10(float(bo["p"]) / float(bu["p"]))
ss_ = g("fig2", "b", "subfamily_split")
if sorted(v_["rank_gained"] for v_ in ss_.values()) != sorted(sr.values()) or set(ss_) != {"KASSS", "KMSKS"}:
    raise ValueError(f"Fig 2B: subfamily_split {ss_} disagrees with subfamily_rank_gained {sr}")
A(f"**B**, Genome-wide unbiased scan, re-run here over the {g('fig2', 'b', 'reliable_clades')} audited reliable clades with "
  f"the families and procedure (its {g('fig2', 'b', 'reliable_clades_raw_flag')}-clade raw-flag run is first reproduced exactly): "
  f"{c(g('fig2', 'b', 'n_tested'))} of {c(g('fig2', 'b', 'n_families_total'))} families (MMseqs2, 30% identity) have a discordant clade "
  f"({c(g('fig2', 'b', 'n_tested_raw_flag'))} in the raw-flag run). One point per family: loss clades gained − lost (x) vs −log10 p of the "
  f"sign test (y). MetRS-L (the union of its families, = per-genome call) {bu['n10']}:{bu['n01']} ({p(bu['p'])}), #1 gained; "
  f"{(lambda n_: 'no other family' if n_ == 0 else f'{n_} other famil' + ('y' if n_ == 1 else 'ies'))(g('fig2', 'b', 'non_metrsl_gained_with_p_le_metrsl'))} "
  f"as strong; next, {bo['name']} {bo['n10']}:{bo['n01']} "
  f"({p(bo['p'])}), {marg:.1f} log10 units weaker. Lost controls (as clustered): "
  + ", ".join(f"{k} {v[0]}:{v[1]}" for k, v in g("fig2", "b", "lost_control_families").items())
  + f"; HMM unions GatC {ctl['GatC']['n10']}:{ctl['GatC']['n01']}, AsnA (gain control) {ctl['AsnA']['n10']}:{ctl['AsnA']['n01']}. Subfamily "
  f"split (not drawn): at 30% identity MetRS-L falls into {se['30% n_MetRS-L_families']} families, the two main ones #{ss_['KASSS']['rank_gained']} "
  f"(KASSS-type, {ss_['KASSS']['n10']}:{ss_['KASSS']['n01']}, as-clustered q = {se['as-clustered 30%']['q']:.3f}) and "
  f"#{ss_['KMSKS']['rank_gained']} (KMSKS-type, {ss_['KMSKS']['n10']}:{ss_['KMSKS']['n01']}) among gained families; at 50% into "
  f"{se['50% n_MetRS-L_families']} families (largest #{se['as-clustered 50%']['rank_gained']}). The union stays #1 under presence ≥1 genome "
  f"({se['30% t1g']['n10']}:{se['30% t1g']['n01']}) and ≥80% ({se['30% t80']['n10']}:{se['30% t80']['n01']}), genome-size-matched sisters "
  f"({se['30% t50, genome-size-matched sisters']['n10']}:{se['30% t50, genome-size-matched sisters']['n01']}), 50% clustering, clades "
  f"collapsed to GTDB families (+{se['collapsed to GTDB families']['plus']}/−{se['collapsed to GTDB families']['minus']}, "
  f"{se['collapsed to GTDB families']['units']} units; the raw-flag run, unchanged by the audit because the demoted clade is a whole family "
  f"unit without MetRS-L) and the single-MAG tier ({se['single-MAG tier t50']['n10']}:{se['single-MAG tier t50']['n01']}, "
  f"{se['single-MAG tier t50']['n_clades']} clades). " + _scan_delta() + "\n")
cx = g("fig2", "c", "carry_excluding_artefacts"); wo = g("fig2", "c", "reliable_without_MetRSL"); rr_ = g("fig2", "c", "two_by_two_raw_flag")
A(f"**C**, MetRS-L in reliable loss clades vs sisters: {rel['pm']} clade+/sister−, {rel['pp']} +/+, {rel['mp']} −/+, {rel['mm']} −/− (sign test "
  f"{rel['pm']}:{rel['mp']}, {p(rel['sign_p'])}); single-MAG clades {sgl['pm']}/{sgl['pp']}/{sgl['mp']}/{sgl['mm']} ({p(sgl['sign_p'])}). MetRS-L is in "
  f"{cx[0]}/{rel['n']} reliable clades, and in {cx[0]}/{cx[1]} after dropping the "
  + " and ".join(w['name'] for w in wo if w['artefact'])
  + " clades that the per-clade check classes as assembly artefacts; "
  + "; ".join(f"the remaining {w['name']} clade is {w['verdict'].lower()}" for w in wo if not w['artefact']) + f". Raw isolate flag: "
  f"{rr_['pm']}/{rr_['pp']}/{rr_['mp']}/{rr_['mm']} over {sum(rr_.values())} clades.\n")
cr_ = g("fig2", "d", "cultured_routeless")
A(f"**D**, Bacterial GTDB {HQ1} with MetRS-L, route-less (no GlnRS and no GatCAB, verified) vs route-bearing (a verified route "
  f"call; final 'bearing' or 'bearing_rescued'); the {sum(dd['unresolved_HQ_bacteria'].values())} high-quality bacterial species with an unresolved route call ("
  + ", ".join(f"{v} {dict(unknown_control_failed='with a failed positive control', unknown_not_verified='not verified').get(k, k.replace('_', ' '))}"
              for k, v in dd['unresolved_HQ_bacteria'].items())
  + f") are in neither group, so {c(dd['all']['routeless'][1])} + {c(dd['all']['bearing'][1])} + {sum(dd['unresolved_HQ_bacteria'].values())} = "
  f"{c(dd['HQ_bacteria'])}. All {dd['all']['routeless'][0]}/{dd['all']['routeless'][1]} vs "
  f"{c(dd['all']['bearing'][0])}/{c(dd['all']['bearing'][1])} (odds ratio {dd['all']['OR']}, Fisher {p(dd['all']['fisher_p'])}); non-MAG genomes (raw NCBI 'isolate' "
  f"flag on both sides) {dd['isolates']['routeless'][0]}/{dd['isolates']['routeless'][1]} vs {dd['isolates']['bearing'][0]}/{c(dd['isolates']['bearing'][1])}; "
  f"cultured route-less isolates (audit; route-bearing genomes not audited) {cr_['census'][0]}/{cr_['census'][1]}, and with the study set "
  f"{cr_['genomes'][0]}/{cr_['genomes'][1]} genomes = {cr_['strains'][0]}/{cr_['strains'][1]} independent strains. Families: every family with "
  f"≥{dd['family_rule']['min_routeless_HQ']} route-less high-quality species and more route-less species than expected if route loss were an artefact of "
  f"MAG incompleteness (model and per-family test: Fig. S{ED['absence']}D), {dd['family_rule']['n_families']} of "
  f"{dd['family_rule']['n_families_ge_min']}, most route-less first; route-bearing denominators are the family's high-quality route-bearing species"
  + (f"; where the two dots of a row would overlap ({_and(dd['dots_offset_vertically'])}), they are offset vertically"
     if dd['dots_offset_vertically'] else "") + f". Not shown, "
  f"at or below the expectation (route-less species, number with MetRS-L, observed/expected): "
  + "; ".join(f"{x_['family']} {x_['routeless']}, {x_['routeless_metrsl']}, {x_['obs_over_exp']:.2f}" for x_ in dd['dropped_families']) + ".\n")
SLOT("fig2:E")
er = g("ed1", "d", "rows"); ep = g("ed1", "d", "pooled"); ec = g("ed1", "d", "clade")
ef = [r for r in er if r["kind"] == "family"]; eo = [r for r in er if r["kind"] == "order"]
eb = [r for r in er if r["kind"] == "legend"]; eg = [r for r in er if r["kind"] == "outgroup"]
if len(eb) != 1 or not eb[0]["group"].startswith("Bacillota") or len(eg) != 1:
    raise ValueError("Fig 2E: expected one outgroup row and one Bacillota legend row")
big5 = sorted(r["group"] for r in ef if r["bearing"][1] + r["routeless"][1] >= 5)
if big5 != sorted(ec["metrsl_families"]):
    raise ValueError(f"Fig 2E: the families with >=5 high-quality species {big5} are not the prep's MetRS-L family set {ec['metrsl_families']}")
if ec["exclusive"] or not ec["mrca"].endswith("o__Coriobacteriales"):
    raise ValueError("Fig 2E: the legend says the five families are not an exclusive clade and their MRCA is the order Coriobacteriales")
oth = ec["other_families"]
if any(r["bearing"][1] + r["routeless"][1] >= 5 for r in ef if r["group"] in oth):
    raise ValueError("Fig 2E: a non-MetRS-L family of the order has >=5 high-quality species; the 'fewer than five' sentence would be wrong")
eof = g("ed1", "d", "order_families")
if sorted(eof) != sorted(r["group"] for r in eo) or any(len(eof[r["group"]]) != r["families"] for r in eo):
    raise ValueError("Fig 2E: order_families does not match the collapsed-order rows")
if any(x["routeless"][1] for v_ in eof.values() for x in v_) or ep["other_orders"]["routeless"][1]:
    raise ValueError("Fig 2E: a collapsed order has route-less species; the legend lists route-bearing counts only")
erl = [r for r in ef if r["routeless"][1]]
if [sum(r["routeless"][i] for r in erl) for i in (0, 1)] != ep["coriobacteriales"]["routeless"]:
    raise ValueError("Fig 2E: per-family route-less counts do not sum to the Coriobacteriales pool")


def _ofam(o):
    """Old 2F drew the families with >=5 high-quality species as rows; the collapsed-order families among them go to the legend."""
    big = sorted([x for x in eof[o] if x["bearing"][1] + x["routeless"][1] >= 5], key=lambda x: (-x["bearing"][1], x["family"]))
    if not big:
        return f"{o} ({len(eof[o])} families, none with ≥5 high-quality species)"
    return (f"{o} ({len(eof[o])} families; route-bearing high-quality species with MetRS-L in the {WORDS.get(len(big), len(big))} with ≥5 high-quality species: "
            + _and([f"{x['family']} {x['bearing'][0]}/{x['bearing'][1]}" for x in big]) + ")")


AM("ed1:D", f"**D**, Route-bearing high-quality species with MetRS-L across the class Coriobacteriia: family-level cladogram from the GTDB r226 bac120 tree "
  f"(topology and support only; {ec['families']} families, each monophyletic in the tree, as is the class). Outgroup: the sister clade of "
  f"the class in the tree ({c(ec['outgroup_species'])} species from {ec['outgroup_classes']} other Actinomycetota classes; support of the "
  f"joining node {ec['outgroup_support']:.0f}), drawn as one collapsed leaf ('{eg[0]['group']}'), "
  f"whose bar pools all Actinomycetota outside the class. The {WORDS.get(len(eo), len(eo))} other orders are collapsed too: "
  + _and([_ofam(r["group"]) for r in eo]) + f". Filled circles: "
  f"support ≥ {g('ed1', 'd', 'support_threshold')} (the tree's internal labels). Bars: route-bearing high-quality species with MetRS-L / all "
  f"route-bearing high-quality species of the family or group (–, none); right column: route-less high-quality species (magenta dot: ≥1). Brackets: the "
  f"order Coriobacteriales and the class. MetRS-L is nearly universal in "
  f"route-bearing members of the order Coriobacteriales ({c(ep['coriobacteriales']['bearing'][0])}/{c(ep['coriobacteriales']['bearing'][1])} "
  f"pooled) and nearly absent outside it (other Coriobacteriia orders {ep['other_orders']['bearing'][0]}/{ep['other_orders']['bearing'][1]}; "
  f"other Actinomycetota {ep['other_actinomycetota']['bearing'][0]}/{c(ep['other_actinomycetota']['bearing'][1])}), consistent with "
  f"MetRS-L being present in the order before the route losses. The {WORDS.get(len(big5), len(big5))} "
  f"families with ≥5 high-quality species ({_and(ec['metrsl_families'])}) are not one exclusive clade: their most recent common ancestor is the "
  f"order Coriobacteriales (support {ec['support']:.0f}; {c(ec['mrca_species'])} species), which also holds {WORDS.get(len(oth), len(oth))} "
  f"families with fewer than five high-quality species ({_and(list(oth))}; {_and([str(v) for v in oth.values()])} species in the tree); "
  f"{ep['coriobacteriales_small_families']['bearing'][0]}/{ep['coriobacteriales_small_families']['bearing'][1]} of their route-bearing high-quality "
  f"species carry MetRS-L. Route-less high-quality species with MetRS-L: {ep['coriobacteriales']['routeless'][0]}/{ep['coriobacteriales']['routeless'][1]} "
  f"in Coriobacteriales (" + ", ".join(f"{r['group']} {r['routeless'][0]}/{r['routeless'][1]}" for r in erl) + f"), "
  f"{ep['other_actinomycetota']['routeless'][0]}/{ep['other_actinomycetota']['routeless'][1]} in other Actinomycetota. "
  f"For comparison, route-bearing {eb[0]['group']}: {eb[0]['bearing'][0]}/{c(eb[0]['bearing'][1])}.\n")
cv_fm = g("fig2", "f", "family"); cv_rm_ = cv_fm["route_metrsl"]; cv_gb = g("fig2", "f", "genera_bracketed"); cv_hf = g("fig2", "f", "reliable_in_family")
cv_rt = g("fig2", "f", "reliable_by_route_pattern"); cv_nrel = g("fig2", "f", "reliable_n"); cv_nph, cv_nfa = g("fig2", "f", "reliable_phyla_families")
cv_sa = g("fig2", "f", "sister_route_agreement"); cv_ex = g("fig2", "f", "exclusivity"); cv_mx = g("fig2", "f", "route_mixing")
cv_ho = g("fig2", "f", "gene_tree_hosts"); cv_hr = cv_ho["reliable"]["nearest_category"]
cv_RT = {"GatCAB": "GatCAB", "GlnRS": "GlnRS", "both": "both"}
cv_rsum = {r_: sum(v.values()) for r_, v in cv_rt.items()}
cv_pat = lambda k: {r_: v[k] for r_, v in cv_rt.items() if v[k]}
if set(cv_pat("clade+/sister+")) != {"GatCAB"} or set(cv_pat("clade-/sister-")) != {"GlnRS"}:
    raise ValueError("Fig 2F legend: 'already in sister' is written as GatCAB-only and 'in neither' as GlnRS-only")
cv_fr_ = lambda k: f"{c(cv_ex['by_route'][k][0])} of {c(cv_ex['by_route'][k][1])} ({100 * cv_ex['by_route'][k][0] / cv_ex['by_route'][k][1]:.1f}%)"
cv_gn, cv_fa_ = cv_ex["genus"], cv_ex["family"]
cv_mf = cv_mx["family"]["min10"]
cv_asn = cv_ex["asnrs_in_gatcab_only"]
if sum(cv_hr.values()) != cv_ho["reliable"]["n"] or set(cv_hr) != {"same family", "same phylum", "other phylum", "unassigned"}:
    raise ValueError("Fig 2F legend: gene-tree host categories changed")
A(f"**F**, Loss starts from either route. Left, the {cv_fm['name']} species tree (the GTDB r226 bac120 subtree at the family's node, pruned to "
  f"its {cv_fm['n_species']} high-quality species; ladderized), tips along x. Tracks: "
  f"the route of each species (colours as in Fig. 1B) and MetRS-L (violet): GlnRS only {cv_rm_['GlnRS'][0]} species ({cv_rm_['GlnRS'][1]} with "
  f"MetRS-L), GatCAB only {cv_rm_['GatCAB'][0]} ({cv_rm_['GatCAB'][1]}), both {cv_rm_['both'][0]} ({cv_rm_['both'][1]}), route-less "
  f"{cv_rm_['route-less'][0]} ({cv_rm_['route-less'][1]}), no call (grey) {cv_rm_['other'][0]} ({cv_rm_['other'][1]}). Triangles: the {len(cv_hf)} reliable loss clades of the family "
  f"(a cultured isolate or ≥2 route-less genomes, as in Fig. 1C; the family has {cv_fm['n_loss_clades']} loss clades in all), coloured by the "
  f"route of the nearest route-bearing sister lineage, taken as the route that was lost. Brackets: "
  + _and([f"*{k}* ({', '.join(f'{n} from {cv_RT[r_]}' for r_, n in sorted(v['reliable_by_sister_route'].items()))})"
          for k, v in cv_gb.items()])
  + f", genera in which reliable losses started from both routes. Right, all {cv_nrel} reliable loss clades ({cv_nph} phyla, {cv_nfa} families) "
  f"by the sister's route (GatCAB {cv_rsum['GatCAB']}, GlnRS {cv_rsum['GlnRS']}, both {cv_rsum['both']}; the sister's "
  f"genomes agree on it, median fraction {cv_sa['median']:.1f}, below 1 for {cv_sa['below_1']} clades) and by MetRS-L (present in ≥50% of the "
  f"clade's and of the sister's genomes, as in C): already in the sister ({cv_rt['GatCAB']['clade+/sister+']}, all with a GatCAB "
  f"sister), gained with the loss ({sum(cv_pat('clade+/sister-').values())}: "
  + ", ".join(f"{cv_RT[r_]} {n}" for r_, n in cv_pat("clade+/sister-").items())
  + f"), in neither ({cv_rt['GlnRS']['clade-/sister-']}, all GlnRS sisters; C). Within taxa, MetRS-L avoids GlnRS: of "
  f"route-bearing high-quality bacterial species, MetRS-L is in {cv_fr_('GatCAB')} GatCAB-only, {cv_fr_('GlnRS')} GlnRS-only and "
  f"{cv_fr_('both')} GlnRS + GatCAB species; stratified by genus (the {cv_gn['n_strata']} genera with species on both sides and ≥1 carrier), "
  f"Mantel–Haenszel odds ratio (GlnRS-containing vs GatCAB-only) {cv_gn['mh_or']:.2f} (CMH χ² {cv_gn['cmh_chi2']:.0f}, {p(cv_gn['cmh_p'])}), "
  f"the MetRS-L fraction higher in the GatCAB-only species in {cv_gn['sign']['all']['higher_gatcab_only']} genera and in the GlnRS-containing "
  f"species in {cv_gn['sign']['all']['higher_glnrs']} ({cv_gn['sign']['all']['tied']} tied; sign "
  f"test {p(cv_gn['sign']['all']['p'])}); by family, odds ratio {cv_fa_['mh_or']:.2f}, {cv_fa_['sign']['all']['higher_gatcab_only']} vs "
  f"{cv_fa_['sign']['all']['higher_glnrs']} families. GlnRS and GluRS2 (a GluRS paralog that "
  "charges only tRNA^Gln, with Glu, for the indirect route) likewise rarely share a genome, though some genomes carry both (Dasgupta & "
  "Basu 2014 *BMC Evol Biol* 14:26). GatCAB-only species with MetRS-L mostly carry AsnRS "
  f"({c(cv_asn['metrsl'][0])} of {c(cv_asn['metrsl'][1])}, vs {c(cv_asn['no_metrsl'][0])} of {c(cv_asn['no_metrsl'][1])} without MetRS-L), so in most of "
  f"them GatCAB is needed only for Gln-tRNA^Gln. The route itself varies within families: {cv_mf['GatCAB_and_GlnRS_only']} of {c(cv_mf['n_taxa'])} "
  f"families with ≥10 route-bearing high-quality species hold both GatCAB-only and GlnRS-only species ({cv_mf['GatCAB_and_GlnRS_only_ge2']} "
  f"with ≥2 of each). MetRS-L gene tree ({c(cv_ho['n_tips'])} GTDB genomes, one MetRS-L each; MAFFT, trimAl -gt 0.5, FastTree LG+Γ): the "
  f"nearest MetRS-L to each sequence is in a genome of the same family for {100 * cv_ho['nn_same_family']:.1f}% of sequences (same phylum "
  f"{100 * cv_ho['nn_same_phylum']:.1f}%); for the {cv_ho['reliable']['n']} reliable clades with MetRS-L, the nearest MetRS-L outside the "
  f"clade is in the same family for {cv_hr['same family']} ({cv_hr['same phylum']} in another family of the phylum, {cv_hr['other phylum']} in "
  f"another phylum, {cv_hr['unassigned']} in a genome without GTDB taxonomy in the census): MetRS-L is inherited within families rather than "
  "brought in with each loss.\n")

op = g("fig2", "g", "operon"); ex = g("ed5", "h", "expression")
gx_ = "the genome's only" if op["n_gltX_genome"] == 1 else f"one of the genome's {op['n_gltX_genome']}"
A(f"**G**, *R. albus* 7 (route-less): {gx_} gltX, "
  f"RUMAL_RS18740, and MetRS-L, in that order on plasmid pRUMAL02 (NC_014825.1), are co-transcribed: RNA-seq depth along pRUMAL02 relative to the mean "
  f"depth over MetRS-L, median (line) and interquartile range (band) over {op['n_runs']} runs; arcs, read pairs spanning gltX→RS18740 "
  f"({op['span_gltX_RS18740'][0]}–{op['span_gltX_RS18740'][1]}) and RS18740→MetRS-L ({op['span_RS18740_MetRSL'][0]}–"
  f"{op['span_RS18740_MetRSL'][1]}) per paired-end run (n = {op['n_PE']}). MetRS-L expression across the runs: Fig. S{ED['metrsl']}H. Public "
  f"SRA data analysis.\n")
AM("ed5:H", f"**H**, *R. albus* 7 (route-less; the operon of Fig. 2G): MetRS-L vs median aaRS TPM per run ({ex['n_runs']} runs, "
  f"{ex['rho']['n_BioProjects']} BioProjects, {ex['rho']['n_studies']} studies; line, y = x); MetRS-L/aaRS median {ex['ratio_median']}, /gltX {ex['over_gltX']}. Co-expression, one definition throughout: Spearman ρ "
  f"between MetRS-L and the module of the other {ex['rho']['n_module_genes']} aaRS genes without gltX (its operon partner), on log TPM centred "
  f"within each of the {ex['rho']['n_studies']} studies: ρ {ex['rho']['rho']:.2f} ({ex['rho']['pct_all_expressed']:.1f}th percentile of "
  f"{c(ex['rho']['n_expressed_genes'])} expressed genes; canonical aaRS against their leave-one-out module, median "
  f"{ex['rho']['aaRS_LOO_median']:.2f}); partial ρ given gltX {ex['rho']['partial_given_gltX']:.2f} ({ex['rho']['partial_pct_all_expressed']:.1f}th "
  f"percentile); leaving out one study at a time {ex['rho']['loo_study'][0]:.2f}–{ex['rho']['loo_study'][1]:.2f}. Public SRA data "
  f"analysis.\n")
ff = g("ed5", "i"); fl = ff["flanks"]
AM("ed5:I", f"**I**, Genomic context of MetRS-L: fraction of route-less ({fl['GluRS (tRNA-synt_1c)'][1]}) and route-bearing "
  f"({fl['GluRS (tRNA-synt_1c)'][3]}) carriers with the gene within ±5 genes (counts at the bars): "
  + "; ".join(f"{k} {v[0]}/{v[1]} vs {v[2]}/{v[3]}" for k, v in fl.items())
  + f". No cupin fusion ({ff['cupin_fusion'][0]}/{ff['cupin_fusion'][1]} carriers). Canonical MetRS (TIGR00398 ≥ TC) is present in "
  f"{c(ff['canonical_MetRS_variants']['TIGR00398_TC'][0])}/{c(ff['canonical_MetRS_variants']['TIGR00398_TC'][1])} high-quality carriers (all high-quality carriers, "
  f"including {ff['hq_carriers']['without_route_call']} without a route call). RUMAL_RS18740 (Fig. 2G) is not a MetRS-L partner: within ±3 genes of "
  f"MetRS-L in {ff['rs18740_colocation'][0]}/{c(ff['rs18740_colocation'][1])} high-quality carriers with a route call (E).\n")
ii = g("fig2", "h"); gp = ii["groups"]
if sum(v_["Lys_K1"] for v_ in gp.values()) != ii["Lys_frame_any"]:
    raise ValueError("Fig 2H: some T-boxes have a Lys codon in a frame other than K+1; reword the frame sentence")
A(f"**H**, T-box upstream of MetRS-L (descriptive, not a calibrated call; Rfam RF00230 cmsearch, E ≤ 10⁻⁴): {ii['n_tbox']} of "
  f"{c(ii['n_carriers'])} MetRS-L genes (" + " + ".join(f"{v} {'own-window' if k == 'self' else 'operon-start'}" for k, v in ii['n_tbox_by_kind'].items())
  + f"). Specifier codon at the calibrated window by host route status (n = {gp['route-bearing HQ']['n']}, {gp['route-less HQ']['n']}, "
  f"{gp['not HQ']['n']}; other genomes = not high-quality), CAA/CAG/GAC/other: "
  + "; ".join(f"{dict({'route-bearing HQ': 'route-bearing', 'route-less HQ': 'route-less', 'not HQ': 'other genomes'}).get(k, k)} "
              f"{v['codon_K'].get('CAA', 0)}/{v['codon_K'].get('CAG', 0)}/{v['codon_K'].get('GAC', 0)}/"
              f"{v['n'] - v['codon_K'].get('CAA', 0) - v['codon_K'].get('CAG', 0) - v['codon_K'].get('GAC', 0)}" for k, v in gp.items())
  + f" (GAC reads Asp, not Gln). Codons K−1, K, and K+1 (the three frames): AUG (Met) in {ii['Met_frame_any']} of {ii['n_tbox']}; AAA/AAG "
  f"(Lys) possible in {ii['Lys_frame_any']}, in each of them at K+1 (+1 frame). Bottom bar: canonical MetRS T-boxes read AUG in "
  f"{ii['calibration']['MetRS_AUG'][0]}/{ii['calibration']['MetRS_AUG'][1]} (outlined: other). Specifier calibration on canonical aaRS "
  f"T-boxes {ii['calibration']['specifier_heldout']} (held-out accuracy); Gln class n = {ii['calibration']['Q_class_n']}. Prior readings: "
  f"Lys (Vitreschak et al. 2008), Met (RegPrecise), Gln (Gutiérrez-Preciado et al. 2009 *MMBR*, Fig. 3, Gln row; and TBDB). Antiterminator "
  f"and Lys-pattern test: Fig. S{ED['metrsl']}F,G.\n")
g3_, g5_ = g("ed4", "c", "g3"), g("ed4", "e", "g5")
if g3_["all_stems_faster"] or g3_["convergent_p05"] or sum(v_[0] for v_ in g5_["discovery_with_gatgln_hit"].values()) \
        or g("ed4", "b", "g2_cross_route_like_pfam"):
    raise ValueError("Fig 2 closing sentence: a supplementary null screen is no longer null; reword")
A(f"No other candidate passes the screens (six null screens and an interaction screen, Fig. S{ED['nulls']}): no other "
  f"clade-specific gain shared across the losses (A), no shared enabler with an aaRS or GATase domain (B), no core gene faster on every "
  f"loss stem (C), no amidation-enzyme moonlighting signal (D), no hidden Gat/GlnRS/YqeY-like coding sequence or fold (E, F) and no "
  f"predicted candidate–GluRS or candidate–tRNA interface (G; ESMFold2 + ipSAE predictions scored against decoys, not observed complexes).\n")

# ================================================================ Fig 3
aa = g("fig3", "a")
A("\n## Figure 3 | MetRS-L is a distinct, conserved class I aaRS lineage\n")


def _runs_phrase(sr_):
    """How MetRS-L's immediate sister behaves across the runs on the drawn tree's alignment (fig3.fig3a_sister_runs)."""
    if sr_["varies_with_model"] and sr_["varies_with_taxon_set"]:
        return "changes between models and taxon sets"
    if sr_["varies_with_taxon_set"]:
        k = len(sr_["same_taxon_set"]["by_model"])
        return f"is the same under the {k} models on this taxon set but changes between taxon sets" if k > 1 else "changes between taxon sets"
    if sr_["varies_with_model"]:
        return "changes between models"
    return f"is the same in all {sr_['n_runs']} runs on this alignment"


def _sister_tally_txt(aa_, at, sis_name, per_run):
    """Fig 3A (no-NP): MetRS-L's immediate sister in this tree, and how often it is the sister across all runs
    (fig3.fig3a_sister_tally): 'unresolved across analyses' unless every run has the same sister. Where the sister here is all of
    MetRS2 (the converged C60 tree), the node MetRS2 without MetRS-L says whether MetRS-L lies inside or beside MetRS2."""
    sp, tl = at["supports"], aa_["sister_tally"]
    cats = tl["categories"]
    c0 = next(c_ for c_ in cats if c_["drawn"])
    mags = [c_ for c_ in cats if c_["kind"] == "MAGs"]

    def name_(c_):
        if c_["kind"] == "MAGs":            # 'alone' where another category has these genomes and more
            sub_ = any(set(c_["genomes"]) < set(x["genomes"]) for x in mags)
            return f"MetRS2 of the {_and(c_['genomes'])} MAG{'s' if len(c_['genomes']) > 1 else ''}" + (" alone" if sub_ else "")
        if c_["kind"] == "all MetRS2":      # with the NP ligases exactly in the runs that have them (fig3a_sister_tally checks)
            return {0: "all of MetRS2", c_["n"]: "all of MetRS2 plus the NP ligases"}.get(
                c_["with_np"], "all of MetRS2 (with the NP ligases where the run has them)")
        return {"archaeo-eukaryotic": "the archaeo-eukaryotic MetRS2 group", "NP": "the NP ligases"}.get(c_["kind"], c_["key"])
    if at["sister_is_m2"]:
        a2, st = sp.get("MetRS2 alone"), aa_["drawing"]["strong_node"]
        if a2 is None or "MetRS2 alone" not in at["key_nodes_marked"]:
            raise ValueError("Fig 3A: MetRS-L is sister to all of MetRS2, but MetRS2 without MetRS-L is not a marked clade")
        uf2, sh2 = (float(v) for v in a2.split("/"))
        weak = not (uf2 >= st["UFBoot"] and sh2 >= st["SH_aLRT"])
        here_ = (f"Here it is sister to all of MetRS2, but MetRS2 without MetRS-L has only {a2.split('/')[0]}% UFBoot ({a2}, open circle), so "
                 f"whether MetRS-L lies inside or beside MetRS2 is unresolved." if weak
                 else f"Here it is sister to all of MetRS2, and MetRS2 without MetRS-L is a clade too ({a2}).")
        others = [f"{name_(c_)} ({c_['n']})" for c_ in cats if not c_["drawn"]]
        if not others:
            return f"{here_} Its immediate sister is {name_(c0)} in all {tl['n_runs']} ML runs{per_run}."
        return (f"{here_} Its immediate sister is {'also ' if weak else ''}unresolved across analyses: {name_(c0)} in {c0['n']} of the "
                f"{tl['n_runs']} ML runs; in the others it is {_and(others, 'or')}{per_run}.")
    sd = at["sister_detail"]
    if c0["kind"] == "MAGs" and sd:
        rs = set(sd["route_status"].values())
        rtxt = ("route-bearing " if rs <= {"bearing", "bearing_rescued"} else "route-less " if rs == {"routeless"} else "")
        hq = ((" that are " if len(c0["genomes"]) > 1 else " (one of the ") + HQ1 + ("" if len(c0["genomes"]) > 1 else ")")
              if all(sd["hq"].values()) else "")
        ln_ = {g_: sd["length"][n] for n, g_ in sd["genome"].items()}
        k = len(c0["genomes"])
        here = lambda sup_: (f"{'a pair of MetRS2 sequences' if k == 2 else f'{k} MetRS2 sequences' if k > 1 else 'a MetRS2 sequence'}"
                             + (f" ({sup_})" if sup_ else "") + f" from {WORDS.get(k, k) if k > 1 else 'a'} {rtxt}MAG{'s' if k > 1 else ''}{hq} "
                             f"({_and(c0['genomes'])}; {_and([str(ln_[g_]) for g_ in c0['genomes']])} aa, against a median of "
                             f"{sd['metrs2_length_median']:.0f} aa for the {sd['n_metrs2_with_length']} genome-derived MetRS2 in the tree)")
        that = "that pair" if k == 2 else "it"
    else:
        here, that = (lambda sup_: sis_name + (f" ({sup_})" if sup_ else "")), "it"
    others = [f"{name_(c_)} ({c_['n']})" for c_ in cats if not c_["drawn"]]
    if not others:
        return f"Its immediate sister, {here(sp['MetRS-L+sister'])}, is the same in all {tl['n_runs']} ML runs{per_run}."
    if at["sister_strong"]:
        return (f"MetRS-L's immediate sister is unresolved across analyses. In this tree it is {here(sp['MetRS-L+sister'])}, but {that} is the "
                f"sister in only {c0['n']} of the {tl['n_runs']} ML runs; in the others it is {_and(others, 'or')}{per_run}.")
    return (f"MetRS-L's immediate sister is unresolved, here ({sp['MetRS-L+sister']}) and across analyses: in this tree it is {here(None)}, the "
            f"sister in {c0['n']} of the {tl['n_runs']} ML runs; in the others it is {_and(others, 'or')}{per_run}.")


def placement_txt(aa_, role):
    """Legend of a placement-tree panel, generated from its registered numbers (fig3._placement_panel): role 'fig3a' (Fig 3A: the tree
    with the NP ligases, or with NONP_3A the no-NP control) or 'ed6a' (Fig. S6A: the tree with the NP
    ligases as the family test). the sentence, then the drawing key. Supports are not printed on the trees
    : the key nodes' UFBoot/SH-aLRT values are listed here."""
    at, dw, sr_ = aa_["tree"], aa_["drawing"], aa_["sister_across_runs"]
    sp, gr, rs_ = at["supports"], at["groups"], at["metrsl_route_status"]
    m2k, has_np = at["m2_key"], at["np_ligases"]
    if at["n_tips"] != sum(gr.values()):
        raise ValueError("Fig 3A: groups do not add up to the tip count")
    if sum(rs_.values()) != gr["MetRS-L"] or at["n_leaves"]["KASSS"] + at["n_leaves"]["KMSKS"] != gr["MetRS-L"]:
        raise ValueError("Fig 3A: MetRS-L route status or subtype counts do not add up")
    if sp[m2k] is None or sp["MetRS1"] is None:
        raise ValueError(f"Fig 3A: the {m2k} or MetRS1 clade is missing; the sentence below would be wrong")
    if has_np != (role == "ed6a" or "phylogeny" not in ED):
        raise ValueError(f"placement legend {role}: tree with NP ligases {has_np} vs NONP_3A {'phylogeny' in ED}")
    st = dw["strong_node"]
    model = at["model"].replace(" (PMSF)", " PMSF")
    types_ = (f"KASSS and KMSKS types each {sp['KASSS']}" if sp["KASSS"] == sp["KMSKS"]
              else f"KASSS type {sp['KASSS']}, KMSKS type {sp['KMSKS']}")
    sis_name = re.sub(r"\s*\(.*\)$", "", at["immediate_sister"])
    E6 = ED.get("phylogeny")
    per_run = (f" (per run: Fig. S{E6}B)" if role == "fig3a" else " (B)") if E6 else ""
    sis = (f"Its immediate sister is unresolved ({sp['MetRS-L+sister']}) and {_runs_phrase(sr_)}{per_run}." if not at["sister_strong"]
           else f"Its immediate sister here, {sis_name} ({sp['MetRS-L+sister']}), {_runs_phrase(sr_)}{per_run}.")
    if role == "fig3a" and E6:                         # the sister here, and the tally across all runs
        sis = _sister_tally_txt(aa_, at, sis_name, per_run)
    rsn = {"routeless": "route-less", "bearing": "route-bearing", "not_HQ": "not high-quality", "unknown_control_failed": "with a failed positive control"}
    rs_txt = lambda rsn: _and([f"{rs_[k]} {rsn.get(k, k.replace('_', ' '))}" for k in ("routeless", "bearing", "not_HQ", "unknown_control_failed") if k in rs_]
                  + [f"{v} {k.replace('_', ' ')}" for k, v in rs_.items() if k not in rsn])
    n_other = sum(k not in ("routeless", "bearing") for k in rs_)               # drawn light grey ('not assessed')
    grey_ = {0: "", 1: "; the last light grey", 2: "; the last two light grey"}.get(n_other, f"; the last {n_other} light grey")
    sx, sk = at["sister"], at["sister_kind"]
    og = at["outgroups"]; oth_ = og["others"]
    if len(og["leaf_class"]) != 1 or not re.fullmatch(r"outgroup \((.+)\)", og["leaf_class"][0]):
        raise ValueError(f"Fig 3A: outgroup leaf_class {og['leaf_class']} not 'outgroup (<class>)'")
    ocls = re.fullmatch(r"outgroup \((.+)\)", og["leaf_class"][0]).group(1)
    ufb = aa_["ufboot"]          # IQ-TREE's log (fig3.iqtree_log): converged within the default limit (no clause), with -nm, or not
    ufb_txt = ("" if ufb["converged"] and ufb["nm"] is None
               else f"; UFBoot run to convergence, stopping after {ufb['iterations']:,} of up to {ufb['nm']:,} iterations" if ufb["converged"]
               else f"; UFBoot had not converged within {ufb['nm'] or ufb['iterations'] - 1:,} iterations")
    tree_ = (f"ML tree of {at['n_tips']} MetRS-family sequences ({model}; rooted on {'/'.join(og['root_types'])}; UFBoot/SH-aLRT{ufb_txt})")
    clade_ = f"MetRS-L forms one clade ({sp['MetRS-L']}; {types_}). "
    if role == "ed6a":
        nf = aa_["np_family_test"]
        if not (nf["n_clade"] == nf["n_runs"] and nf["n_metrsl_inside"] == 0):
            raise ValueError("ED6A: the NP ligases are not one clade without MetRS-L in every run; the family-test sentence would be wrong")
        rng = (f"{nf['support_range'][0]}" if len(nf["support_range"]) == 1 else f"{nf['support_range'][0]} to {nf['support_range'][-1]}")
        head = (f"**A**, The family test. The {WORDS.get(nf['n'], nf['n'])} MetRS-like hydrazine synthetases of natural-product biosynthesis "
                f"({_and([SPB(l_) for l_ in nf['labels']])}; tRNA-independent; Aravind et al. 2010 *Biol Direct*; Zhao et al. 2021 *Nat Commun*; "
                f"Spb40-like: the MetRS-like domain of an Spb40-like protein from a negamycin gene cluster of *Kitasatospora purpeofusca*, "
                f"XOW80570.1) form "
                f"their own clade in all {nf['n_runs']} runs that include them (UFBoot/SH-aLRT {rng}; here {nf['drawn_tree']['support_UF_SH']}; "
                f"the runs are listed in B), and MetRS-L never falls inside it. {tree_}; Fig. 3A shows the same alignment without the "
                f"ligases. {clade_}It branches with MetRS2-type MetRS and the NP ligases ({sp[m2k]}), apart from MetRS1. {sis} ")
    elif has_np:                                       # the sentence
        head = (f"**A**, {tree_}. {clade_}It branches with MetRS2-type MetRS and the MetRS-like hydrazine synthetases of "
                f"natural-product biosynthesis ({sp[m2k]}), apart from MetRS1. {sis} ")
    else:
        lo_ = aa_["np_left_out"]
        head = (f"**A**, {tree_}, without the {WORDS.get(len(lo_['leaves']), len(lo_['leaves']))} MetRS-like hydrazine synthetases of natural-product biosynthesis (the tree "
                f"with them, the family test: Fig. S{E6}A). {clade_}It branches with MetRS2-type MetRS ({sp[m2k]}), apart from "
                f"MetRS1. {sis} ")
    n2 = dw["group_arcs"]["MetRS2"]
    arcs = {2: "two", 3: "three", 4: "four"}.get(n2, str(n2))
    grp_txt = (f"MetRS1 ({gr['MetRS1']}, light blue), MetRS2 ({gr['MetRS2']}, blue"
               + (f"; {arcs} arcs, as MetRS2 without MetRS-L{' and the NP ligases' if has_np else ''} is not a clade"
                  if n2 > 1 and not at["MetRS2_alone_monophyletic"] else "")
               + f"), MetRS-L ({gr['MetRS-L']}, violet)" + (f", NP ligases ({gr['NP']}, brown)" if has_np else "")
               + f", and {og['n']} {ocls} outgroups ({_and(og['types'])}; grey)")
    opl = oth_["placement"] if oth_["n"] else None
    root_txt = (f"; the root is the split between the {og['n_root']} {'/'.join(og['root_types'])} leaves and the rest"
                + ("" if not (opl and opl["monophyletic"])
                   else f", and the {oth_['n']} {'/'.join(oth_['types'])} leaves form a clade ({opl['support']}), sister to the whole MetRS family"
                   if opl.get("sister_to_ingroup")
                   else f", and the {oth_['n']} {'/'.join(oth_['types'])} leaves group with " + _and(opl["with_groups"]) + f" ({opl['with_support']})"))
    whose = "the " if at["source"] == "main" else "the "
    m2_name = "MetRS2 + MetRS-L" + (" + NP ligases" if has_np else "")
    pairs = [("MetRS-L", "MetRS-L")]
    if sk["kind"] == "archaeo-eukaryotic":
        if not (sx["groups"] == {"MetRS2": sx["n"]} and sx["domains"].get("reference", 0) == len(sx["references"])):
            raise ValueError("Fig 3A: sister composition is not the archaeo-eukaryotic MetRS2 group the legend describes")
        refs_ = _and([r.split(" MetRS")[0].split()[0].lower() for r in sx["references"]])
        pairs.append((f"MetRS-L with its immediate sister in this tree (grey arc; {whose}{sis_name}, {sx['n']} leaves: "
                      f"{sx['domains'].get('d__Archaea', 0)} archaeal and {sx['domains'].get('d__Bacteria', 0)} bacterial MetRS2 and the {refs_} "
                      f"cytoplasmic MetRS)", "MetRS-L+sister"))
    elif sk["kind"] == "MAGs":
        kg = len(sk["genomes"])
        pairs.append((f"MetRS-L with its immediate sister in this tree (grey arc; MetRS2 of {WORDS.get(kg, kg) if kg > 1 else 'a'} "
                      f"MAG{'s' if kg > 1 else ''}: {_and(sk['genomes'])})", "MetRS-L+sister"))
    elif sk["kind"] == "groups":
        pairs.append((f"MetRS-L with its immediate sister in this tree (grey arc; {sx['n']} leaves: "
                      + _and([f"{v} {k}" for k, v in sx["groups"].items()]) + ")", "MetRS-L+sister"))
    elif not at["sister_is_m2"]:
        raise ValueError(f"Fig 3A legend: no text for MetRS-L's sister of kind {sk['kind']!r} ({at['immediate_sister']!r})")
    pairs.append((m2_name + (" (MetRS-L's immediate sister here is all of MetRS2)" if at["sister_is_m2"] else ""), m2k))
    if "MetRS2 alone" in at["key_nodes_marked"]:                                 # fig3._fig3a_key_nodes
        pairs.append(("MetRS2 without MetRS-L", "MetRS2 alone"))
    pairs.append(("MetRS1", "MetRS1"))
    nodes_ = "; ".join(f"{d_} {sp[k]}" for d_, k in pairs)
    cut = dw["shortened_branches"]
    cut_txt = "".join(f" The {SPB(k.split(' [')[0].split('_')[0])} branch ({v:.2f} substitutions per site) is drawn shortened (//)." for k, v in cut.items())
    body = (f"Circular layout; branches coloured where the whole subtree is one group: {grp_txt}{root_txt}. Rings, from the inside: group; "
            f"MetRS-L subtype (KASSS-type {at['n_leaves']['KASSS']}, light violet; KMSKS-type {at['n_leaves']['KMSKS']}, violet); host route "
            f"status of each MetRS-L ({rs_txt(rsn if HQ1 in head else dict(rsn, not_HQ='not from ' + HQ1))}; magenta, route-less; blue, route-bearing{grey_}). Circles, key nodes (filled, UFBoot ≥ "
            f"{st['UFBoot']} and SH-aLRT ≥ {st['SH_aLRT']}; open, lower support); their UFBoot/SH-aLRT: {nodes_}. *E. coli* MetRS, a "
            f"{at['ecoli']['group']}-type reference, is labelled.{cut_txt} Scale bar, {dw['scale_bar']:g} substitution per site.")
    return head + body + "\n"


A(placement_txt(aa, "fig3a"))
bp = g("fig3", "b", "proteins")
kas_b = {k: v for k, v in bp.items() if k.endswith("MetRS-L")}
A("**B**, Domain architectures to scale (MetRS-L and NP domains from the structure-based segmentation; *E. coli* MetRS mapped through TM-align; "
  "class Ic references from Pfam); the domain key above the panel applies to B and C. Ticks, CxxC motifs; text in the Rossmann C-half, the KMSKS-like "
  "signature. NP ligases (Spb40-like: XOW80570.1, not the characterized Spb40): N-terminal cupin and C-terminal extension (PP), labelled; grey boxes: the *E. coli* MetRS OB fold and the GlnRS "
  "β-barrel; light grey: other class Ic regions. Among the KASSS-type members, "
  f"{_and([md_abbr(k.replace(' MetRS-L', '')) for k, v in kas_b.items() if v['n_CxxC'] == 0])} have no CxxC knuckle"
  + "".join(f"; {md_abbr(k.replace(' MetRS-L', ''))} has {v['n_CxxC']} (regex match)" for k, v in kas_b.items() if v['n_CxxC'] > 0)
  + f"; the D1 model instead carries a predicted Cys3His site in the connective peptide (Fig. S{ED.get('phylogeny', '?')}D). *B. stolpii* MetRS-L, a "
  f"KMSKS-type member, has {bp['B. stolpii MetRS-L (KMSKS-type)']['n_CxxC']} CxxC.\n")
ov = g("fig3", "c", "overlay"); dov = {x["segment"]: x for x in ov["domains"]}; ref_ = md_species(ov["reference"])
A(f"**C**, *B. fibrisolvens* DSM 3071 (D1) MetRS-L (WP_242951204.1, {ov['n_res']} aa), the ortholog used in the experiments: AlphaFold3 "
  f"model (full MSA, no templates; top-ranked sample; mean pLDDT {r1(ov['mean_plddt'])}, pTM {ov['ptm']:.2f}) coloured by the structure-based domains (key in B; "
  f"Rossmann N-half {dov['D1_Rossmann_N']['start']}–{dov['D1_Rossmann_N']['end']}, connective peptide {dov['D2_insertion']['start']}–{dov['D2_insertion']['end']}, Rossmann C-half "
  f"{dov['D3_Rossmann_C_KMSKS']['start']}–{dov['D3_Rossmann_C_KMSKS']['end']}, anticodon-binding {dov['D4_Cterm']['start']}–{dov['D4_Cterm']['end']}), "
  f"superposed by TM-align on {ref_[:-1] + '; light grey)' if ref_.endswith(')') else ref_ + ' (light grey)'}: TM-score {ov['tm_query']:.2f} (normalised by the model) / {ov['tm_ref']:.2f} "
  f"(normalised by 1F4L), RMSD {ov['rmsd']:.1f} Å over {ov['aligned']} aligned residues. The tRNA^Met and Met placements and the marked residues: "
  f"Fig. S{ED.get('phylogeny', '?')}D.\n")
pz = g("fig3", "d", "pocket")
_pz_e = ", ".join(x["ecoli"] for x in pz["contacts"]); _pz_d = ", ".join(x["d1"] for x in pz["contacts"] if x["d1"])
_pz_cm = pz["carried_met_min_dist_A"]
A(f"**D**, The amino-acid pocket, zoomed in: *E. coli* MetRS with its bound L-Met (crystal structure, PDB 1F4L chain A) and the same "
  f"region of the *B. fibrisolvens* D1 MetRS-L model of C, drawn with one camera after the superposition of C. Sticks: the "
  f"{pz['n_contacts']} residues with a heavy atom within {pz['contact_cutoff_A']:g} Å of the Met in the crystal ({_pz_e}; the columns of E) "
  f"and the MetRS-L residues aligned to them by TM-align ({_pz_d}; model pLDDT {pz['d1_plddt_min']:.1f}–{pz['d1_plddt_max']:.1f}); "
  f"{pz['n_identical']} of the {pz['n_contacts']} are identical. Dark: I297/H301 and, at the same positions, MetRS-L N388/Y392 (boxed in E). "
  f"Green carbons, the Met; on the model, translucent: the crystal Met carried over by the superposition, which marks where the amino acid "
  f"sits in MetRS and is not a modelled MetRS-L ligand (Y392 comes within {_pz_cm['d1_392']:.2f} Å of it, N388 {_pz_cm['d1_388']:.2f} Å; "
  f"in the crystal, I297 {_pz_cm['ecoli_297']:.1f} Å and H301 {_pz_cm['ecoli_301']:.1f} Å). Atoms in front of a plane "
  f"{pz['clip_front_A']:g} Å before the Met are not drawn.\n")
lt = g("fig3", "e", "logo_top")
A(f"**E**, Met-pocket residues (*E. coli* numbering, 1F4L) in MetRS, MetRS-L, and NP ligases; filled cells differ from *E. coli* (violet tint: "
  f"MetRS-L; brown tint: NP ligases; grey: the canonical *L. parvula* MetRS). The row 'same, by structure' is the TM-align mapping of the "
  f"*L. parvula* MetRS-L AlphaFold2 model onto 1F4L. Logo: residue frequency at the robust pocket positions over all "
  f"{g('fig3', 'e', 'n_representatives_in_alignment')} MetRS-L representatives (colours by chemistry: hydrophobic black, small/polar green, "
  f"Asn/Gln lavender, basic blue, acidic red; route-less and route-bearing hosts separately: Fig. S{ED.get('phylogeny', '?')}F). †256–260 align "
  f"differently in the {g('fig3', 'e', 'n_representatives_in_alignment')}-representative alignment. Boxed: {g('fig3', 'e', 'boxed')}, the "
  f"hypothesis behind the pocket mutants.\n")
lt6 = g("ed6", "f", "logo_top")
if lt6 != lt:
    raise ValueError("Fig S6F: the route-status logo residues differ from the Fig 3E registration of the same alignment")
AM("ed6:F", f"**F**, The pocket logo of Fig. 3E by host route status: residue frequency at the robust pocket positions over the MetRS-L "
  f"representatives in route-less and in route-bearing hosts (n in the panel titles; {g('ed6', 'f', 'n_representatives_in_alignment')} "
  f"representatives in all). Positions 297 and 301: {lt6['RL']['297']} and {lt6['RL']['301']} in route-less hosts, {lt6['RB']['297']} and "
  f"{lt6['RB']['301']} in route-bearing hosts (top residue and its frequency).\n")
k335 = g("ed6", "e", "K335_column")


def _subtype_sentence():
    """draft text : the subtype census over all carriers (fig3._subtype_census, which raises unless the tables,
    the census calls and the draft values agree)."""
    sc = g("ed6", "e", "subtype_census"); scs = sc["subtypes"]; bvd = sc["bacteriovoracaceae"]
    if set(scs) != {"KASSS-type", "KMSKS-type", "neither_motif"}:
        raise ValueError(f"Fig S6E: subtype categories {sorted(scs)}; the sentence names three")
    bv = lambda st_: (bvd.get("KMSKS-type", {}).get(st_, 0), sum(v.get(st_, 0) for v in bvd.values()))
    nm = {"KASSS-type": "KASSS-type", "KMSKS-type": "KMSKS-type", "neither_motif": "neither motif"}
    return (f" Across all {c(sc['carriers'])} carriers (one MetRS-L per genome; the rule: KMSKS-type with KMSK[ST] and no K[AS]SS, "
            f"KASSS-type with K[AS]SS and no KMSK[ST]), route-less / route-bearing / other genomes (not high-quality, or without a resolved "
            f"route call): " + ", ".join(f"{nm[k]} {c(scs[k]['RL'])} / {c(scs[k]['RB'])} / {c(scs[k]['NA'])}" for k in nm)
            + f"; route-bearing KASSS-type carriers by family, the top five of {c(sc['rb_kasss_n'])}: "
            + ", ".join(f"{f_} {c(n_)}" for f_, n_ in sc["rb_kasss_top5"])
            + f"; Bacteriovoracaceae carry the KMSKS type (route-less {bv('RL')[0]} of {bv('RL')[1]} carriers, route-bearing "
            f"{bv('RB')[0]} of {bv('RB')[1]}).")


AM("ed6:E", f"**E**, HIGH and KMSKS signatures by subtype, as residue-frequency logos at *E. coli* MetRS positions (KASSS-type n = "
  f"{g('ed6', 'e', 'subtypes')['KASSS']}, all representatives without a KMSK[ST] motif; KMSKS-type n = {g('ed6', 'e', 'subtypes')['KMSKS']}). "
  f"The KASSS type lacks the catalytic K335: at that column the KASSS-type representatives carry "
  + ", ".join(f"{a} {n}" for a, n in k335['KASSS_type'].items()) + f" of {k335['KASSS_type_n']} (S in {k335['KASSmotif'].get('S', 0)}/"
  f"{k335['KASSmotif_n']} of those with a K[AS]SS motif; the other {k335['KASSS_type_n'] - k335['KASSmotif_n']} lack the "
  f"motif), and the KMSKS type "
  + ", ".join(f"{a} {n}" for a, n in k335['KMSKS_type'].items()) + f" of {k335['KMSKS_type_n']}. TM-align of the D1 model on *E. coli* MetRS "
  f"maps K332 to D1 {k335['D1_struct']['K332']} and K335 to D1 {k335['D1_struct']['K335']}." + _subtype_sentence() + "\n")

# ================================================================ Fig 4 (in vivo test; replicate experiment spotted 2026-12-16)
f4b = g("fig4", "b"); f4c = g("fig4", "c", "summary"); f4d = g("fig4", "d", "summary"); e7p = g(ED_SPOTS, "a", "photos")
rng = lambda v: f"{v[0]:.2f}–{v[1]:.2f}"
span = lambda v: str(v[0]) if len(v) == 1 else f"{v[0]}–{v[-1]}"          # sorted counts: [2, 3] -> '2–3', [0] -> '0'
_sd = f4b["representative"]["sum_abs_dev_from_median"]
_r7, _r3 = f4d["robustness"]["0.7"], f4d["robustness"]["0.3"]
_r7m = sorted(set(_r7["metrsl"]["0.02pct_Ara"]) | set(_r7["metrsl"]["0.2pct_Ara"]))
_r7c = sorted({a for v in _r7["controls"].values() for a in v}); _r3c = sorted({a for v in _r3["controls"].values() for a in v})
A("\n## Figure 4 | MetRS-L partially complements *glnS1*(ts) *E. coli* at 42 °C\n")
A("**A**, The assay. *E. coli* AB4143 and AB4135 (both *glnS1*(ts) *glnX44*; AB4143 also *rpsL71*) carry a temperature-sensitive GlnRS: "
  "they grow at 30 °C and stop at 42 °C, where tRNA^Gln is no longer charged. *E. coli* has no GatCAB and its GluRS does not make "
  "Glu-tRNA^Gln, so growth at 42 °C needs another source of charged tRNA^Gln. Test genes are expressed from P_BAD on pAM014 (*araC*, "
  "CloDF13 origin, *aadA*) and induced with L-arabinose; on 0.2% glucose P_BAD is repressed. Right, the expected outcomes; the question "
  "mark, the outcome under test. Growth reports that "
  "the GlnRS block is bypassed, not which amino acid is attached to tRNA^Gln; that is the job of the in vitro charging assay [pending].\n")
A(f"**B**, One replicate ({f4b['shown']['strain']}, replicate {f4b['shown']['replicate']}) at 42 °C on 0.2% glucose, 0.02%, and 0.2% "
  f"arabinose, and at 30 °C on 0.2% arabinose; every plate of the four replicates is in Fig. S{ED['spots']}. The replicate shown "
  "is the one closest to the median of the four at 42 °C (smallest summed absolute deviation of relative density, as in C, over the five "
  "non-GlnRS constructs, every medium and dilution: " + ", ".join(f"{k.replace(' rep', ' replicate ')} {v:.2f}" for k, v in _sd.items())
  + "). Rows: *E. coli* GlnRS (*glnS*, native codons; positive control); vector (the parent pAM014, which carries λ cI under P_BAD); "
  "FLAG–MetRS-L and untagged MetRS-L of *B. fibrisolvens* D1 (WP_242951204.1); FLAG–MetRS-L H31A/H34A/K433A (catalytic mutant: both HIGH histidines "
  "and the KASSS-loop lysine); FLAG-tagged canonical MetRS of the same strain (WP_073388692.1). MetRS-L and MetRS genes are *E. coli* "
  "codon-optimized. Columns: a 1:5 series (5^0 to 5^−7) of cells at OD600 1.0, 3 µL per spot, on 15 cm LB-spectinomycin (50 µg/mL) plates, "
  f"photographed {e7p['read_h']} h after spotting. Each tile is the square around one spot of the spot grid fitted to the photo, cut after "
  "a whole-image flat-field correction (each colour channel divided by its smoothed agar background); white lines separate tiles "
  "(`experiments/src/spot_assay_quant_15cm.py`).\n")
A(f"**C**, Spot density (mean luminance of the spot minus the median of the agar around it) relative to the mean of the two *E. coli* "
  f"GlnRS spots of the same plate and dilution (Fig. S{ED['spots_quant']}C), along the series at 42 °C on 0.2% arabinose; "
  f"points, the {WORDS[f4c['n_replicates']]} replicates (two strains, two transformant colonies of the same plasmid clone in each); lines, their "
  f"mean. MetRS-L, with or without FLAG, reaches {rng(f4c['metrsl_5_0_to_5_1'])} of the GlnRS density at 5^0 and 5^−1, "
  f"{rng(f4c['metrsl_5_2'])} at 5^−2 (≥ {f4d['threshold']} in {f4c['metrsl_5_2_dense']} of {f4c['metrsl_5_2_n']} spots) and at most "
  f"{f4c['metrsl_5_3_on_max']:.2f} from 5^−3 on. The vector, the catalytic mutant, and canonical MetRS give {rng(f4c['controls_5_0'])} at 5^0 "
  f"and at most {f4c['controls_5_1_on_max']:.2f} further down. Profiles on every medium: Fig. S{ED['spots_quant']}A.\n")
A(f"**D**, Dense spots (relative density ≥ {f4d['threshold']}) per series of eight at 42 °C, on glucose and across the arabinose "
  f"titration; bars, the mean of the four replicates; dots, the replicates; dotted line, *E. coli* GlnRS. MetRS-L gives {span(f4d['metrsl_induced'])} dense spots in "
  f"every replicate on 0.02% and 0.2% arabinose and {span(f4d['metrsl_off'])} on glucose, 0%, and 0.002% arabinose; the vector, the catalytic "
  f"mutant and canonical MetRS give {span(f4d['controls_arabinose'])} on every arabinose plate and {span(f4d['controls_glucose'])} on "
  f"glucose; *E. coli* GlnRS gives {span(f4d['v14_all'])}. With a threshold of 0.7, MetRS-L still gives {span(_r7m)} on 0.02% and 0.2% "
  f"arabinose and every control gives {span(_r7c)}; with 0.3, controls reach {span(_r3c)}.\n")
A("MetRS-L thus restores dense growth at 42 °C only when induced, and only at the high-density end of the series: its spots stop by "
  "5^−3, whereas *E. coli* GlnRS grows at every dilution at 42 °C and every construct does at 30 °C (B; Figs. S"
  f"{ED['spots']} and S{ED['spots_quant']}B), so complementation is partial. The first experiment (AB4143, "
  f"ten-fold series) gave the same pattern, except that 0.002% arabinose already sufficed there (Fig. S{ED['spots_first']}).\n")

# ================================================================ ED1 (clade-level trees)
fa = g("ed1", "b", "bacteriovoracia"); fb = g("ed1", "b", "butyrivibrio")
A(f"\n## Figure S{ED['trees']} | Route losses by clade and family, and MetRS-L across the Coriobacteriia\n")
cl = [x for x in g("ed1", "a", "clades") if x["n_known"] >= 3]
A(f"**A**, Atopobiaceae and other Coriobacteriia: species tree of {g('ed1', 'a', 'n_tips')} genomes from up to {g('ed1', 'a', 'markers')['max']} "
  f"concatenated single-copy markers (median {g('ed1', 'a', 'markers')['median']:.0f} per genome), rooted on the Coriobacteriia outgroup; "
  f"columns (key below the panel): route status, non-MAG (raw isolate flag), GatA/GatB (≥200 bits), GatC (≥ trusted cutoff), GlnRS, GluRS, "
  f"AsnA (shown for isolates and genomes of {HQ1} only); low-quality MAGs faded. Shaded: {g('ed1', 'a', 'loss_clades')} maximal "
  f"route-less clades, {g('ed1', 'a', 'ge3')} with ≥3 route-less genomes, and {g('ed1', 'a', 'with_isolate')} with cultured isolates "
  f"(route-less/cultured isolates: " + "; ".join(f"*{x['name']}* {x['n_known']}/{x['n_iso']}" for x in cl) + "). The Atopobiaceae bar on the left marks the family span.\n")
A(f"**B**, Bacteriovoracia ({fa['tips']} genomes; {fa['isolate_or_HQ']} isolates or high-quality genomes: GlnRS {fa['GlnRS']}, GatCAB {fa['GatCAB']}, route-less "
  f"{fa['routeless']}) and *Butyrivibrio* ({fb['tips']} genomes; GlnRS {fb['GlnRS']}, route-less {fb['routeless']}) species trees with route genes "
  f"and the tRNA-Gln discriminator (A73; cells of low-quality MAGs are blank, not assessed); the tip pattern is consistent with GatCAB being lost before GlnRS in Bacteriovoracaceae ("
  f"loss-order analysis; no ancestral states are drawn). *Halobacteriovorax_A* and *UBA845* are GTDB genus names (*UBA845*, a "
  f"placeholder genus).\n")

SLOT("ed1:C")
SLOT("ed1:D")

# ================================================================ ED2 (absence of the route)
fsb = g("ed2", "a", "frameshift_blastx")


def _ed2a_headline():
    """The headline of old Fig 1E (right), 'no hidden or decayed route gene', restated once the evidence still says so."""
    g5_ = g("ed4", "e", "g5")
    if fsb["routeless_route_gene_regions"] != 0 or sum(v_[0] for v_ in g5_["discovery_with_gatgln_hit"].values()):
        raise ValueError("ED2A headline: blastx found route-gene regions or an unannotated ORF has a route-gene HMM hit; reword")
    return (f"No hidden or decayed route gene is found in the route-less genomes (unannotated ORFs: Fig. S{ED['nulls']}E,F).")


irow = {r["member"]: r for r in g("ed2", "b", "rows")}
th = g("ed2", "b", "top_hits"); gdt = g("ed2", "b", "gatD_top_hit")
A(f"\n## Figure S{ED['absence']} | Route-gene absence and the number of independent losses\n")
A(f"**A**, Frameshift-aware sequence search (DIAMOND blastx --frameshift with route-gene references from the study-set proteomes) over "
  f"{fsb['n_routeless_genomes']} route-less and {fsb['n_sister_genomes']} route-bearing sister genomes: fraction of genomes with a "
  f"route-gene region, Wilson 95% intervals. Route-less genomes: {fsb['routeless_route_gene_regions']} route-gene regions "
  + "(" + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in fsb['routeless_genomes_with_hit'].items()) + " genomes); sister positive controls, "
  + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in fsb['sister_found'].items()) + " carriers. "
  + _ed2a_headline() + "\n")
A(f"**B**, Fold level: best Foldseek score of any of the {c(g('ed2', 'b', 'n_models'))} ESMFold2 models of the *L. parvula* proteome (NCBI RefSeq, "
  f"GCF_000024225.1) per fold-library member "
  f"(magenta) vs the weakest positive control (dark grey): "
  + ", ".join(f"{lab_} {irow[m_]['lpar_esm2_max']:,.0f} vs {irow[m_]['pos_min']:,.0f}" for m_, lab_ in
              (("gatA", "GatA"), ("gatB", "GatB"), ("gatC", "GatC"), ("gatE", "GatE"), ("yqeY", "YqeY")))
  + " bits. The highest *L. parvula* scores are paralogs, named per row: "
  + "; ".join(f"{md_species(k.replace('D. rad.', 'D. radiodurans'))} {v['bits']:,.0f} bits, {v['locus']} ({v['product'].replace('--', '–')})"
              for k, v in th.items() if k.startswith(('GatE', 'GatD', 'GlnRS')))
  + f". GatD*: the hit is {gdt['locus']} ({gdt['product'].replace('--', '–')}; best fold-library match {gdt['best_member']}). "
  + ("The three GlnRS rows hit the same locus. " if g("ed2", "b", "gln_rows_same_locus") else "")
  + f"The GluRS row is a presence control (*L. parvula*'s own GluRS, {th['GluRS']['locus']}, {th['GluRS']['bits']:,.0f} bits)."
  + (f" Where the two dots of a row would overlap ({_and(g('ed2', 'b', 'dots_offset_vertically'))}), they are offset vertically."
     if g("ed2", "b", "dots_offset_vertically") else "") + "\n")
bits = g("ed2", "c", "bits"); prg = g("ed2", "c", "paralog_regions")
A(f"**C**, Best HMM scores (bits; log scale, 0 = no hit) per route gene in the {g('ed2', 'c', 'n_routeless_isolates')} route-less isolates of "
  f"the study set ({g('ed2', 'c', 'n_routeless_isolates_audited_cultured')} audited cultured; magenta: proteins; ×: unexplained six-frame "
  f"translations) vs non-MAG genomes carrying the route (blue; raw isolate flag, not audited; {g('ed2', 'c', 'n_GatCAB_isolates')} GatCAB+, "
  f"{g('ed2', 'c', 'n_GlnRS_isolates')} GlnRS+); black bars, trusted cutoffs. Maximum unexplained six-frame scores "
  + ", ".join(f"{k} {v['sixframe_unexplained_max']}" for k, v in bits.items()) + " bits; the GlnRS β-barrel domain (tRNA-synt_1c_C, not "
  f"plotted) {g('ed2', 'c', 'beta_barrel_sixframe_unexplained_max')} bits. In the GatE and GatD* columns the blue points are GatCAB+ bacteria "
  f"scored with the archaeal GatDE models (paralog hits; maxima " + ", ".join(f"{k} {bits[k]['route_bearing_max']:.0f}" for k in ("GatE", "GatD*"))
  + " bits, " + ("all below the trusted cutoffs" if all(bits[k]['route_bearing_max'] < bits[k]['TC'] for k in ("GatE", "GatD*"))
                 else "some above the trusted cutoff") + f"). *Paralog hits (route-less regions hit by the GatD reference: L-asparaginase "
  f"{prg['GatD_asparaginase'][0]}/{prg['GatD_asparaginase'][1]}; by the GlnRS reference: GluRS {prg['GlnRS_GluRS'][0]} and GluQ-RS "
  f"{prg['GlnRS_GluQRS'][0]} of {prg['GlnRS_GluRS'][1]}; blastx + PGAP products).\n")
gi = g("ed2", "d"); gm, gcl, gsf, gnm = gi["model"], gi["classes"], gi["significant_frac_metrsl"], gi["no_metrsl_routeless"]
if gnm["above_line_routeless_le2"] + len(gnm["ge3_above"]) != gnm["above_line"]:
    raise ValueError("ED2D: no-MetRS-L families above the line do not split into <=2 and the >=3 list")
_ex = lambda v: f"{v:.1f}" if v >= 1 else f"{v:.2g}"           # expected route-less species as printed
_ceil2 = lambda v: f"{math.ceil(v / 10 ** (math.floor(math.log10(v)) - 1)) * 10 ** (math.floor(math.log10(v)) - 1):.2g}"   # bound, 2 sig. digits, up
_g3 = gnm["ge3_above"]
A(f"**D**, Route loss beyond assembly incompleteness is significant only in MetRS-L families (the control behind the family rule of Fig. 2D). "
  f"Observed vs expected route-less GTDB {HQ1} per GTDB family, one point per family with ≥1 route-less high-quality species "
  f"({gm['families_with_routeless']} of the {c(gm['families_hq'])} families with a high-quality bacterial species); dashed line, observed = expected. "
  f"Expected: every species carries its route(s), and a MAG is called route-less only when all of its route loci fall in the part of the "
  f"genome that was not assembled or binned. For a high-quality species represented by a MAG (NCBI category 'derived from metagenome' or 'derived "
  f"from single cell') with CheckM2 completeness c (as a fraction) and k detected routes (GlnRS, GatCAB, GatDE), P(route-less call) = "
  f"(1 − c)^k; route-less species and the {gm['rescued_k1']} 'bearing_rescued' genomes (no route in the HMM call) count as k = 1, the choice "
  f"that gives the largest expectation; isolates count as complete (P = 0). The expectation is the sum of P over all of the family's high-quality "
  f"species, route-less ones included. One-sided Poisson test, P(X ≥ observed | expected), Benjamini–Hochberg over all "
  f"{c(gm['families_hq'])} families (families without route-less species, P = 1). Colour: share of the family's route-less species with "
  f"MetRS-L, more than half (violet, filled; {gcl['most']} families), some but at most half (violet, open; {gcl['some']}), none (grey; "
  f"{gcl['none']}). Large markers: q < {gm['q_threshold']:g} (Benjamini–Hochberg). Labels: the significant families, and the {len(gi['fig2d_dropped'])} families "
  f"with ≥{dd['family_rule']['min_routeless_HQ']} route-less species that fall at or below the line and so are not shown in Fig. 2D"
  + "".join(f"; {_and([x_['family'] for x_ in grp_])} ({'; '.join(str(x_['routeless']) + ' vs ' + _ex(x_['expected']) for x_ in grp_)}) "
            f"coincide and share a label"
            + "".join(f", the grey marker of {x_['family']} lying under {grp_[0]['family']}'s" for x_ in grp_[1:]
                      if x_['cls'] == 'none' and grp_[0]['cls'] != 'none')
            for grp_ in gi["coincident_labels"])
  + f". The {len(gi['significant'])} significant families all have MetRS-L in {100 * gsf['min']:.0f}–{100 * gsf['max']:.0f}% of their "
  f"route-less species: "
  + ", ".join(f"{x_['family']} {x_['routeless']} vs {_ex(x_['expected'])} expected" if i_ == 0 else f"{x_['family']} {x_['routeless']} vs {_ex(x_['expected'])}"
              for i_, x_ in enumerate(gi["significant"]))
  + f" (q ≤ {_ceil2(gsf['max_q'])}). None of the {gnm['n']} families whose route-less species all lack MetRS-L shows a significant excess "
  f"(smallest P = {gnm['min_p']['p']:.2g}, {gnm['min_p']['family']}, {gnm['min_p']['routeless']} vs {_ex(gnm['min_p']['expected'])}; q = "
  f"{gnm['min_p']['q']:.2g}). {gnm['above_line']} of them lie above the line: {gnm['above_line_routeless_le2']} with one or two route-less "
  f"species, and {len(_g3)} with {'/'.join(sorted({str(x_['routeless']) for x_ in _g3}))} each ({', '.join(x_['family'] for x_ in _g3)}; "
  f"P = {min(x_['p'] for x_ in _g3):.2f}–{max(x_['p'] for x_ in _g3):.2f}). The model over-predicts artefacts: the "
  f"{c(gi['families_without_metrsl']['n'])} families with no MetRS-L in any high-quality species have {gi['families_without_metrsl']['routeless']} "
  f"route-less species against {gi['families_without_metrsl']['expected']:,.1f} expected (ratio {gi['families_without_metrsl']['ratio']:.2f}). "
  + _and([f"{x_['family']} ({x_['routeless']} vs {_ex(x_['expected'])} expected; {x_['routeless_metrsl']} with MetRS-L)" if i_ == 0
           else f"{x_['family']} ({x_['routeless']} vs {_ex(x_['expected'])}; {x_['routeless_metrsl']})" for i_, x_ in enumerate(gi["metrsl_below_line"])])
  + " carry MetRS-L but fall below the line.\n")
ee = g("fig2", "e"); cg = ee["counterexample_genomes"]; bc = cg["by_check"]
nfrag = bc.get("MetRS-L fragment/short gene present", 0); nweak = bc.get("weak MetRS-L-like (L>M, 100-300)", 0)
nnone = sum(v for k, v in bc.items() if k.startswith("no MetRS-L"))
if nfrag + nweak + nnone != cg["total"]:
    raise ValueError(f"Fig 2E: counterexample classes {bc} do not add up to {cg['total']}")
AM("fig2:E", f"**E**, Route-less MAG species without MetRS-L are mostly assembly artefacts: a conspecific genome carries a route in "
  f"{ee['species']['without'][0]}/{ee['species']['without'][1]} species without vs {ee['species']['with_'][0]}/{ee['species']['with_'][1]} with "
  f"MetRS-L (Wilson 95% intervals; Fisher {p(ee['species']['p'])}; genome level {ee['genomes']['without'][0]}/{ee['genomes']['without'][1]} vs "
  f"{ee['genomes']['with_'][0]}/{ee['genomes']['with_'][1]} conspecific genomes, {p(ee['genomes']['p'])}). {cg['total']} route-less high-quality genomes lack "
  f"a full-length MetRS-L ({nfrag} carry a fragment, {nweak} a weak hit, {nnone} none). No cultured isolate lacks MetRS-L "
  f"({cg['cultured_without_MetRSL']} of them); the one non-MAG genome among them, "
  + "; ".join(f"{a_} (NCBI: {v['organism']}), is not a cultured isolate but an uncultured symbiont assembled from the {v['isolation_source']} of "
              f"*{v['host']}*"
              + ((f"; glnS is intact in {v['assemblies']['glnS_intact']} of its {v['assemblies']['n']} independent assemblies, and the "
                  f"{v['assemblies']['glnS_absent']} without it interleave with glnS+ assemblies (Mash: the nearest assembly of "
                  + ("each" if v['assemblies']['absent_nearest_is_glnS_plus'] == v['assemblies']['glnS_absent'] else f"{v['assemblies']['absent_nearest_is_glnS_plus']} of them")
                  + " is glnS+; genome-level check, results/mless_clades.tsv, profile/mless/escacola_locus.tsv and escacola_mash.tsv)")
                 if v['assemblies'] else "") for a_, v in cg['flagged'].items()) + ".\n")

SLOT("ed2:E")

# ================================================================ ED3 (Gln decoding in route-less genomes and proteomes)
kq = g("ed3", "a", "lineages")
A(f"\n## Figure S{ED['decoding']} | Gln decoding in route-less genomes and proteomes\n")
A(f"**A**, Gln codons are still read as Gln: CAA/CAG at Gln-invariant and Glu-invariant columns of a {g('ed3', 'a', 'n_panel_genes')}-gene "
  f"panel (GTDB r226 Prodigal proteins) per lineage (Wilson 95%); route-less {g('ed3', 'a', 'Qinv_range_routeless')[0]}–{g('ed3', 'a', 'Qinv_range_routeless')[1]} vs "
  f"route-bearing {g('ed3', 'a', 'Qinv_range_bearing')[0]}–{g('ed3', 'a', 'Qinv_range_bearing')[1]}; *Fannyhessea* {'/'.join(f'{int(x_):,}' for x_ in kq['FAN']['Einv'].split('/'))} at "
  f"Glu-invariant sites"
  + (f"; arrowheads mark intervals that run past the axis ({', '.join(g('ed3', 'a', 'clipped_intervals'))})" if g('ed3', 'a', 'clipped_intervals') else "")
  + ".\n")
bb = g("ed3", "b", "D1_vs_Bfib_C")
A(f"**B**, GluRS substitutions between each route-less genome and its closest route-bearing relative (route of the relative in brackets), "
  f"magenta at tRNA-contact residues (*T. thermophilus* GluRS numbering; the MAFFT L-INS-i alignment). *B. fibrisolvens* D1 vs "
  f"*B. fibrisolvens_C*: {g('ed3', 'b', 'Bfib_vs_BfibC')[0]} of {g('ed3', 'b', 'Bfib_vs_BfibC')[1]} at contacts; {bb['substitutions']} "
  f"substitutions over {bb['aligned']} aligned positions ({100 * bb['identity']:.1f}% identity). Names: *H. vibrionivorans* BALOs_7, "
  f"*H. marinus* SJ, *B. stolpii*, *L. parvula*, *Parafannyhessea*, *A. deltae*, *A. minutum*, *O. massiliensis* (*Olegusella*), "
  f"*Olsenella_I*, *F. vaginae*, *B. proteoclasticus*.\n")
A(f"**C**, tRNA-Gln discriminator per lineage (fraction of loci; light grey: other bases or no discriminator called; RL / RB = route-less / "
  f"route-bearing; magenta dots mark route-less lineages); A73 in route-less Bacteriovoracaceae {g('ed3', 'c', 'BAC_A73')['routeless']:.2f} vs "
  f"{g('ed3', 'c', 'BAC_A73')['bearing']:.2f} of loci in route-bearing members.\n")
A(f"**D**, Glutamate synthase (GltB central domain) per lineage, fraction of genomes (labels as in C; magenta bars: route-less lineages); "
  f"absent from {g('ed3', 'd', 'Atopobiaceae_lineages_without_GOGAT')} route-less Atopobiaceae lineages.\n")
eo3 = g("ed3", "e", "per_organism_drawn")
A(f"**E**, The proteomics detail behind Fig. 1E (same samples and search): left, Asn sites observed as Asp (+0.984 Da; chemical "
  f"deamidation, the positive control of the readout) at AAC (open) and AAT (filled) codons; right, Gln sites observed as Lys (+0.036 Da, "
  f"precursor mass only) at CAA (open) and CAG (filled); per organism, Wilson 95% intervals; magenta, the route-less strain; blue, "
  f"route-bearing controls. "
  + "; ".join(f"{NAMES.get(t, t)}: Asn AAC {pct(o['N_AAC']['frac'])}, AAT {pct(o['N_AAT']['frac'])}; +0.036 at CAA {pct(o['K_CAA']['frac'])}, "
              f"CAG {pct(o['K_CAG']['frac'])}; Gln/Asn +0.984 ratio {po[t]['Q_over_N']:.3f}" for t, o in eo3.items())
  + f". Gln carries +0.984 at {min(g('ed3', 'e', 'Q_over_N_range')):.3f}–{max(g('ed3', 'e', 'Q_over_N_range')):.3f} of the Asn rate in "
  f"every strain (about a twentieth), as expected for deamidation. Asn Δ (*B. fibrisolvens* − pooled controls) {pps(rdo['N_any']['diff'])} pp. "
  + "".join(f"Q→K (+0.036 Da), {lab_}: Δ {pps(rdo[k_]['diff'])} pp (95% CI {pps(rdo[k_]['ci'][0])} to {pps(rdo[k_]['ci'][1])}; MDE "
            f"{pct(rdo[k_]['mde'])}): {VW[rdo[k_]['verdict']](rdo[k_])}"
            + ((lambda kc: f"; the events are site-concentrated ({kc['bfib']['sites']} sites hold {100 * kc['bfib']['share']:.0f}% of "
                           f"{kc['bfib']['events']} events; in the controls {min(v['sites'] for t, v in kc.items() if t != 'bfib')}–"
                           f"{max(v['sites'] for t, v in kc.items() if t != 'bfib')} sites hold {100 * min(v['share'] for t, v in kc.items() if t != 'bfib'):.0f}–"
                           f"{100 * max(v['share'] for t, v in kc.items() if t != 'bfib'):.0f}%)" + kfu_txt())(pr["K_CAA_site_concentration"])
               if (k_ == "K_CAA" and pr.get("K_CAA_site_concentration")) else "")
            + ". " for k_, lab_ in (("K_any", "all Gln"), ("K_CAA", "CAA"), ("K_CAG", "CAG")) if k_ in rdo)
  + "MS2 spectra are ion-trap CID, so Q→K is assessed at the precursor level only and +0.984 localisation is approximate. "
  + (f"Adjusted check (lme4 glmer, replicate + slice model, which ignores site clustering): Q→K OR {_o('K_all')} (all Gln), {_o('K_CAA')} "
     f"(CAA" + (f"; driven by the {pr['K_CAA_followup']['high_sites']} site-concentrated positions" if pr.get("K_CAA_followup") else "")
     + f") and {_o('K_CAG')} (CAG)" + (f"; Asn deamidation OR {_o('N_all')} (site-intercept model {_o('N_all', 'site_AGQ10')})" if "N_all" in GTB else "")
     + ". " if GTB and not GM.get("partial") else "")
  + "\n")
vd3 = g("ed3", "f", "variants_drawn"); mx3 = g("ed3", "f", "max_upper_bound")
if vd3[0]["variant"] != "primary" or vd3[0]["view"] != "all":
    raise ValueError(f"Fig. S{ED['decoding']}F: the first (magenta) row is not the primary all-PSM analysis")
for k_, r_ in (("any", "Q_any"), ("CAA", "Q_CAA"), ("CAG", "Q_CAG")):
    if vd3[0][k_]["diff"] != rdo[r_]["diff"] or vd3[0][k_]["ci"] != rdo[r_]["ci"]:
        raise ValueError(f"Fig. S{ED['decoding']}F: the primary {k_} row differs from the Fig 1E readout {r_}")
nx3 = sum(r_[k_]["excess"] for r_ in vd3 for k_ in ("any", "CAA", "CAG"))
A(f"**F**, The six pre-registered variants of the Fig. 1E excess (*B. fibrisolvens* − controls, Search 2, site-bootstrap 95% intervals; "
  f"unrounded verdict tables) for all Gln, CAA, and CAG codons, each axis on its own scale: three control sets (pooled controls; "
  f"the two controls without *E. hallii*; *E. hallii* searched with the study's EH1-only database) by two views (all PSMs; single-site "
  f"peptides). Magenta, the primary analysis (pooled controls, all PSMs; Fig. 1E); grey, the sensitivity variants; the line marks zero. Δ in "
  f"percentage points (95% CI), all Gln / CAA / CAG: "
  + "; ".join(f"{r_['label'].replace('E. hallii', '*E. hallii*')} " + " / ".join(
      f"{pps(r_[k_]['diff'])} ({pps(r_[k_]['ci'][0])} to {pps(r_[k_]['ci'][1])})" for k_ in ("any", "CAA", "CAG")) for r_ in vd3)
  + f". Largest upper bounds: {100 * mx3['All Gln']:.3f} (all Gln), {100 * mx3['CAA']:.3f} (CAA), and {100 * mx3['CAG']:.3f} pp (CAG). "
  + ("No interval lies above zero" if nx3 == 0 else f"{nx3} intervals lie above zero")
  + (lambda bz: f"; {len(bz)} lie below zero ({'; '.join(bz)})." if bz else ".")(
      [f"{r_['label'].replace('E. hallii', '*E. hallii*')}, {'all Gln' if k_ == 'any' else k_}" for r_ in vd3 for k_ in ("any", "CAA", "CAG")
       if r_[k_]["ci"][1] < 0]) + "\n")

# ================================================================ ED4 (no other candidate)
A(f"\n## Figure S{ED['nulls']} | Targeted screens find no other candidate\n")
g1, g2, g3 = g("ed4", "a", "g1"), g("ed4", "b", "g2"), g("ed4", "c", "g3")
g4, g5, g6 = g("ed4", "d", "g4"), g("ed4", "e", "g5"), g("ed4", "f", "g6")
A(f"**A**, Clade-specific gains: {g1['strict_families']} *Lancefieldella*-only families have no strong homolog in other route-less lineages "
  f"(maximum fraction of genomes {g1['max_strong_fraction_other_routeless']:.2f}); the AsnA gain (positive control, bottom row) is recovered "
  f"(≥ 0.9 of genomes) in {g1['AsnA_gain_lineages']} route-less Atopobiaceae lineages, all of which are shown"
  + (f" ({', '.join(g('ed4', 'a', 'g1_columns')['not_in_family_table'])} has no column in the family table: white, not assessed)"
     if g('ed4', 'a', 'g1_columns')['not_in_family_table'] else "") + "; light grey = 0.\n")
A(f"**B**, Enabler families per loss-prone clade ({', '.join(f'{CLADE_NAME.get(k, k)} {v}' for k, v in g2['per_clade'].items())}); "
  f"{g2['cross_clade_families']} cross-clade homologs ({g('ed4', 'b', 'g2_cross_label')}), "
  + ("none with an aaRS or GATase Pfam domain" if g('ed4', 'b', 'g2_cross_route_like_pfam') == 0
     else f"{g('ed4', 'b', 'g2_cross_route_like_pfam')} with an aaRS or GATase domain") + ".\n")
A(f"**C**, Core convergent evolution: {g3['all_stems_faster']}/{g3['n_genes']} core genes faster on every loss stem (magenta line); "
  f"{g3['convergent_p05']} with excess convergent substitutions (empirical p < 0.05).\n")
A(f"**D**, Amidation-family enzymes: at most {g4['max_frac']:.2f} of loss stems faster; minimum convergent-substitution p = "
  f"{float(g4['min_p_emp']):.3f}.\n")
A(f"**E**, Unannotated ORFs: six-frame ORFs (ATG, GTG, or TTG to stop; 50–1,500 codons) of the {WORDS.get(fsb['n_routeless_genomes'], fsb['n_routeless_genomes'])} "
  f"route-less and {WORDS.get(fsb['n_sister_genomes'], fsb['n_sister_genomes'])} sister genomes of A with less than half of their length in an annotated CDS or RNA gene, "
  f"searched with the route HMMs (E ≤ 10). {c(g5['n_discovery'])} ORFs "
  + "(" + ", ".join(f"{c(v[1])} {k.replace('routeless', 'route-less')}" for k, v in g5['discovery_with_gatgln_hit'].items()) + "): "
  + ("none" if not sum(v[0] for v in g5['discovery_with_gatgln_hit'].values()) else str(sum(v[0] for v in g5['discovery_with_gatgln_hit'].values())))
  + " with a Gat/GlnRS-specific model hit. Positive controls, recovered by their own family model (≥ 25 bits): the GatA, GatB, GatC, and "
  f"GlnRS genes of the sisters removed from the annotation, {g5['hidden_route'][0]}/{g5['hidden_route'][1]}; GluRS genes removed the same way, "
  f"{g5['hidden_GluRS'][0]}/{g5['hidden_GluRS'][1]}; fragments of the hidden GatA, GatB, GatC, and GlnRS genes with a premature stop codon or a "
  f"1-nt deletion at the middle codon, {g5['lesion_in_frame'][0]}/{g5['lesion_in_frame'][1]} of the ORFs in the gene's frame (≥ "
  f"{g5['lesion_in_frame_min_own_bits']:.1f} bits; {g5['lesion_out_of_frame'][1]} out-of-frame stand-ins, where no in-frame ORF of ≥ 50 codons "
  f"existed, are not recovered: {g5['lesion_out_of_frame'][0]}/{g5['lesion_out_of_frame'][1]}).\n")
tp = g6["top_raw_hits"]; abd = g6["above_decoy"]
A(f"**F**, {c(g6['n_discovery'])} of these ORFs ({', '.join(f'{v:,} {k}' for k, v in g6['n_discovery_by_set'].items())} genomes; "
  f"{g6['n_discovery_not_folded']} with ambiguous codons not folded) folded with ESMFold2 and searched against the Gat/GlnRS/YqeY fold library; "
  f"each ORF's best score is divided by the decoy maximum of the same library member (the best score of any ESMFold2 model of the *L. parvula* "
  f"proteome; dashed line = 1). Unannotated ORFs reach at most {math.ceil(100 * g6['discovery_max_ratio']) / 100:.2f}× their member's decoy maximum ({c(g6['n_no_hit'])} have "
  f"no hit); the {g6['hidden']['n']} hidden route genes score at least {g6['hidden']['min_ratio']:.1f}× (≥ {g6['hidden']['min_bits']:.0f} bits) and "
  f"{g6['lesion']['above_decoy_max']} of {g6['lesion']['n']} lesion fragments at least {g6['lesion']['min_ratio_above']:.1f}× (≥ "
  f"{g6['lesion']['min_bits_above']:.0f} bits; every in-frame fragment; {g6['positive_no_gatgln_hit']} fragments have no fold hit). The highest raw "
  f"scores of unannotated ORFs are below their member's decoy maximum: "
  + "; ".join(f"an ORF most similar to {x['best_swissprot'].replace('--', '–')} (Swiss-Prot) in a {x['set'].replace('routeless', 'route-less')} genome "
              f"({x['bits']:.0f} bits vs {x['member']} decoy maximum {x['decoy_max']:.0f})" for x in tp)
  + f"; neither is a route gene. {g6['discovery_above_decoy_max']} ORFs exceed their member's decoy maximum (magenta circles), all weakly ({abd['bits'][0]:.0f}–"
  f"{abd['bits'][1]:.0f} bits, probability ≤ {math.ceil(100 * abd['prob_max']) / 100:.2f}; members "
  + ", ".join(f"{k} {v}" for k, v in abd['members'].items())
  + f"; {', '.join(f'{v} {k}' for k, v in abd['sets'].items())})" + (f"; {g6['discovery_equal_decoy_max']} equal it" if g6['discovery_equal_decoy_max'] else "")
  + ".\n")
hh = g("ed4", "g", "ipsae")
A(f"**G**, Interaction screen (ESMFold2 + ipSAE): positives Gat subunit pairs (max {hh['Gat subunit pairs (positive)']['max']:.2f}) and "
  f"GluRS × tRNA-Gln (median {hh['GluRS × tRNA-Gln (positive)']['median']:.2f}); strict candidates (max "
  f"{max(hh['strict candidates × GluRS']['max'], hh['strict candidates × tRNA-Gln']['max']):.3f}) and amidation enzymes (max "
  f"{max(hh['amidation enzymes × GluRS']['max'], hh['amidation enzymes × tRNA-Gln']['max']):.3f}) score like decoys.\n")

# ================================================================ ED5 (MetRS-L expression and genomic context)
A(f"\n## Figure S{ED['metrsl']} | MetRS-L: expression (in culture and in vivo), genomic context, and T-boxes\n")
cn5 = g("ed5", "a", "condition_names"); rp5 = g("ed5", "a", "replicates")
A(f"**A**, *B. fibrisolvens* DSM 3071 pure-culture proteomes (MaxLFQ; public Suppl. Table 6 of Morais et al. 2026 *Nat Microbiol*); "
  f"conditions: wheat-straw fiber or fructose, cell pellet or culture supernatant. MetRS-L is detected in every single-culture cell pellet "
  f"({g('ed5', 'a', 'pellet_replicates_detected')[0]}/{g('ed5', 'a', 'pellet_replicates_detected')[1]} replicates, "
  f"{g('ed5', 'a', 'unique_peptides_pellets')[0]}–{g('ed5', 'a', 'unique_peptides_pellets')[1]} unique peptides each); per replicate: "
  + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in rp5.items()) + f". MaxLFQ reports it in {g('ed5', 'a', 'detected')} conditions, rank "
  + ", ".join(f"{cn5[k]} {v['rank']}" for k, v in g('ed5', 'a', 'per_condition').items() if v['rank'] == v['rank'])
  + " among quantified aaRS (labels at the bottom; ND = not reported by MaxLFQ).\n")
lys = g("ed5", "b", "carrier_isolates_with_LysRS")
nm5 = g("ed5", "b", "routeless_carrier_non_MAG_vs_cultured")
if g("ed5", "b", "domain") != "bacteria only":
    raise ValueError("ED5B: the legend says bacteria only")
A(f"**B**, LysRS in MetRS-L carriers and in route-bearing genomes without MetRS-L (bacterial {HQ1}; rows by route status, MetRS-L, and "
  f"genome set, non-MAG or all): fraction of genomes with a LysRS, strict call (filled dot; k/n at the right; bar, Wilson 95% interval) and "
  f"relaxed call (open circle). Non-MAG carriers (raw NCBI 'isolate' flag on both sides; the {nm5['non_MAG_MetRSL']} route-less ones match "
  f"the {nm5['cultured']} audited cultured route-less isolates, since the one uncultured flagged genome lacks MetRS-L) with a LysRS "
  f"{lys['strict']} (strict call), {lys['relaxed']} (relaxed).\n")
rn = g("ed5", "c", "rnaseq")
A("**C**, MetRS-L expression in public RNA-seq (median MetRS-L TPM / median aaRS TPM, range over runs; magenta = route-less; ρ: Spearman with "
  "the species' aaRS module computed for every species, all aaRS genes, BioProject-centred; Fig. 2G gives the gltX-free, "
  "study-centred value for *R. albus* 7): "
  + "; ".join(f"{md_binomial(k.split(' (')[0])} {v['ratio']:.2g} (n = {v['n_runs']}" + (f", ρ {v['rho_aaRS']:.2f}".replace("-", "−") if v['rho_aaRS'] is not None else "") + ")"
              for k, v in rn.items()) + ".\n")
fvg = g("ed5", "d", "fvag_invivo")
A(f"**D**, *F. vaginae* MetRS-L in vivo: {fvg['n_runs']} VMRC vaginal metatranscriptomes (PRJNA797778: first 2 M spots per run, 3 M for 2 runs, "
  f"competitive bowtie2 mapping to a 20-genome vaginal panel, MAPQ ≥ 10, featureCounts on *F. vaginae* DSM 15829 CDS). For the {fvg['n_pass']} runs "
  f"with ≥{c(fvg['min_reads'])} *F. vaginae* CDS reads, per-gene TPM divided by the run's median over the {fvg['n_genes'] - 1} canonical aaRS "
  f"(box: interquartile range; line: median; whisker: 10th–90th percentile; ▼: the whisker continues below 1/32 because some runs have no "
  f"reads for that gene: " + ", ".join(f"{k} {100 * v:.0f}% of runs" for k, v in g('ed5', 'd', 'whiskers_below_axis')['genes'].items())
  + f"), MetRS-L in violet: MetRS-L at {fvg['median_ratio']:.3f}× the aaRS "
  f"median (IQR {fvg['iqr'][0]:.3f}–{fvg['iqr'][1]:.3f}; zero MetRS-L reads in {fvg['zero_read_runs']} run), median rank {fvg['rank_median']:.0f} of "
  f"{fvg['n_genes']}; pooled over the {fvg['pooled_n_runs']} runs with ≥1,000 reads {fvg['pooled_ratio']:.3f} (run bootstrap 95% CI "
  f"{fvg['pooled_ci'][0]:.3f}–{fvg['pooled_ci'][1]:.3f}; rank {fvg['pooled_rank']}). Across runs MetRS-L varies less than the median aaRS (CV "
  f"{fvg['cv']:.2f} vs {fvg['aaRS_cv_median']:.2f}) and co-varies with the aaRS module like a canonical aaRS (Spearman ρ {fvg['rho_module']:.2f}; "
  f"canonical aaRS vs their leave-one-out module, median {fvg['rho_loo_median']:.2f}; MetRS-L at the {ordn(fvg['rho_pct_vs_loo'])} percentile of "
  f"them; ρ with the ribosomal-protein module {fvg['rho_ribosomal']:.2f}; MetRS-L's ρ with the aaRS module ranks at the "
  f"{ordn(fvg['rho_pct_all_expressed'])} percentile of all {c(fvg['n_expressed_genes'])} expressed *F. vaginae* genes): housekeeping-like "
  f"expression in the host.\n")
rs5 = g("ed5", "e", "rs18740")
lct = g("ed5", "e", "loss_clade_test")
gn = g("fig2", "g", "operon")["genes"]
if not (max(gn["gltX"][:2]) < min(gn["RS18740"][:2]) and max(gn["RS18740"][:2]) < min(gn["MetRS-L"][:2])):
    raise ValueError(f"RS18740 is not between gltX and MetRS-L on pRUMAL02: {gn}")
RS5_HEAD = {"next to MetRS-L": "homologs within ±3 genes of MetRS-L", "present": "homologs anywhere in the genome"}
rs5_g = {}
for k, v in rs5.items():
    h_, t_ = k.split(": ", 1)
    if h_ not in RS5_HEAD:
        raise ValueError(f"ED5E: unexpected RS18740 row {k!r}")
    rs5_g.setdefault(h_, []).append(f"{t_.replace(', ', ' ')} {v[0]}/{v[1]:,}")
if not all(v["p"] > 0.05 for v in lct.values()):
    raise ValueError(f"ED5E: a loss-clade sign test for RS18740 has p <= 0.05 ({lct}); the 'no association' sentence would be wrong")
A("**E**, RUMAL_RS18740 (the gene between gltX and MetRS-L in *R. albus* 7, Fig. 2G) is not a MetRS-L partner. In bacterial "
  f"high-quality species with a route call, by host route status and MetRS-L subtype or presence: "
  + "; ".join(f"{RS5_HEAD[h_]}, {', '.join(v_)}" for h_, v_ in rs5_g.items())
  + ". Loss-clade sign test for the homolog: "
  + "; ".join(f"{k} {v['n10']}:{v['n01']} (p = {v['p']:.3g}, n = {v['n']})" for k, v in lct.items())
  + " (the per-clade table, audited tiers; raw flag: " + "; ".join(f"{k} {v['n10']}:{v['n01']}, n = {v['n']}" for k, v in g("ed5", "e", "loss_clade_test_raw_flag").items())
  + f"). No association with route loss ({'both' if len(lct) == 2 else 'all'} p > 0.05).\n")
an5 = g("ed5", "f", "antiterminator_by_group")
SHOW = {"route-bearing HQ": "route-bearing", "route-less HQ": "route-less", "not HQ": "other genomes (not high-quality)"}
A(f"**F**, Antiterminator of the MetRS-L T-boxes of Fig. 2H: the base N that pairs with the tRNA discriminator (C pairs G73; U pairs A73), "
  f"by host route status, C/U/other: " + "; ".join(f"{SHOW.get(k, k)} {v['C']}/{v['T']}/{v['other']} (n = {v['n']})" for k, v in an5.items())
  + f". The tRNA-Gln discriminators of the lineages: Fig. S{ED['decoding']}C. Descriptive; RF00230 cmsearch.\n")
ly = g("ed5", "g", "lys_test"); lw = g("ed5", "g", "lys_test_own_window"); lca = g("ed5", "g", "all_canonical_aaRS_CAA_at_K")
A(f"**G**, Lys-pattern test ({dict(table='tbox_lys_pattern_test.tsv').get(ly['source'], ly['source'])}): if the MetRS-L T-boxes were Lys T-boxes misread as Gln, they would read AAA/AAG at the "
  f"specifier position K. Canonical LysRS T-boxes: CAA at K {ly['Lys CAA'][0]}/{ly['Lys CAA'][1]}, AAA/AAG at K {ly['Lys AAA'][0]}/"
  f"{ly['Lys AAA'][1]}; MetRS-L T-boxes: CAA at K {ly['MetRS-L CAA'][0]}/{ly['MetRS-L CAA'][1]}, AAA/AAG at K {ly['MetRS-L AAA'][0]}/"
  f"{ly['MetRS-L AAA'][1]} (rotated labels, k/n). The test counts T-box rows, including operon-start windows ({ly['MetRS-L CAA'][1]}); Fig. 2H "
  f"counts genes with a T-box ({g('fig2', 'h', 'n_tbox')} = "
  + " + ".join(f"{v} {'own-window' if k == 'self' else 'operon-start'}" for k, v in g('fig2', 'h', 'n_tbox_by_kind').items())
  + f"); with own windows only the test gives CAA at K {lw['CAA_at_K']}/{lw['n']} and AAA/AAG at K {lw['AAA_or_AAG_at_K']}/{lw['n']}. Across all "
  f"canonical aaRS T-boxes, CAA at K in {lca[0]} of {c(lca[1])}.\n")

SLOT("ed5:H")
SLOT("ed5:I")

# ================================================================ ED6 (MetRS-L phylogeny and structure; only with the no-NP Fig 3A)


def ed6b_txt(b):
    """ED6B legend from the registered rows (fig3.ed5b_rows: the runs + the no-NP control runs)."""
    rows, nm, dr_ = b["rows"], b["sister_names"], b["drawn_rows"]
    gen_tab = [d_ for d_ in rows if d_["table"] == "main"]; co = [d_ for d_ in rows if d_["table"] != "main"]
    co_np = [d_ for d_ in co if not d_["np_ligases"]]; co_gen = [d_ for d_ in co if d_["np_ligases"]]
    mods = lambda ds_: _and(sorted({d_["model_label"] for d_ in ds_}, key=["LG", "C20", "C60", "MF"].index))
    rooted = [d_ for d_ in rows if not d_["unrooted"]]
    n2 = sum(d_["metrs2"] is not None for d_ in rows)
    n1 = sum(bool(d_["metrs1"]) for d_ in rooted)
    if any(d_["metrsl"] is None for d_ in rows):
        raise ValueError("ED6B: MetRS-L is not one clade in every run; the sentence below would be wrong")
    who = (f"the {len(gen_tab)}" + (f" and, from the no-NP control table, {len(co_np)} runs without the NP ligases ({mods(co_np)})"
                               if co_np else "")
           + (f" and the {_and([d_['run'] for d_ in co_gen])}, finished after the table" if co_gen else ""))
    sis_key = "; ".join(f"{k}, " + " or ".join(v) for k, v in nm.items()      # codes that are the description itself (+ a count) need no key
                        if v != [k] and not all(re.fullmatch(re.escape(k) + r" \(\d+\)", x) for x in v))
    uf = sorted({d_["metrsl"].split("/")[0] for d_ in rows})
    uf_txt = f" (UFBoot {uf[0]} in all)" if len(uf) == 1 else ""
    unc = b["ufboot_not_converged"]
    grp_ = {}
    for d_ in rows:                                   # unconverged runs, by taxon set (row order), as the rows are labelled
        if not d_["ufboot"]["converged"]:
            grp_.setdefault(d_["set_label"].replace("\n", " "), []).append(d_["model_label"])
    conv_txt = ("" if not unc["n"] else
                f" IQ-TREE warned that UFBoot ({unc['replicates']:,} replicates) had not converged within its default limit of "
                f"{unc['iteration_limit']:,} tree-search iterations in {unc['n']} of the {unc['n_runs']} runs: " + "; ".join(f"{k} {_and(v)}" for k, v in grp_.items())
                + (f"; it converged in the other {unc['n_runs'] - unc['n']}." if unc["n"] < unc["n_runs"] else "."))
    # a run with -nm is the rerun of a superseded unconverged run (fig3.SUPERSEDED_RUNS): what the first search found
    sup = b["superseded"]
    if set(unc["nm_runs"]) != set(sup):
        raise ValueError(f"ED6B: runs with -nm {sorted(unc['nm_runs'])} vs superseded runs {sorted(sup)}; no sentence for the difference")
    for run, s in sup.items():
        d_, w_ = next(d_ for d_ in rows if d_["run"] == run), s["sister"]
        if not (s["log_now"]["converged"] and not s["log"]["converged"] and s["delta_logL"] > 0 and w_["mags"]
                and w_["groups"] == {"MetRS2": len(w_["leaves"])} and w_["placement"] == "nested within MetRS2"):
            raise ValueError(f"ED6B: the superseded {run} is not the case the sentence below describes")
        k = len(w_["genomes"])
        conv_txt += (f" The {'Fig. 3A run' if dr_.get(run) == 'Fig. 3A' else f'run {run}'} ({d_['set_label'].replace(chr(10), ' ')}, "
                     f"{d_['model_label']}) was repeated with up to {s['log_now']['nm']:,} iterations and converged after "
                     f"{s['log_now']['iterations']:,}; the first, {s['log']['iterations'] - 1:,}-iteration search had stopped on a slightly worse "
                     f"tree (ΔlogL {s['delta_logL']:.1f}) in which MetRS-L was nested within MetRS2, sister to the MetRS2 of the "
                     f"{_and(w_['genomes'])} MAG{'s' if k > 1 else ''} ({w_['support']}).")
    if sup:
        conv_txt += " Immediate-sister calls from the unconverged runs are therefore tentative."
    return (f"**B**, MetRS-L's placement in each of {len(rows)} ML runs ({who}). MetRS-L is one clade in all {len(rows)} runs{uf_txt}; MetRS2 + "
            f"MetRS-L (with the NP ligases where the run has them) is a clade in {n2} of {len(rows)}, and MetRS1 + MetRS-L in "
            f"{'none' if n1 == 0 else n1} of the {len(rooted)} rooted runs. Columns: MetRS-L clade, UFBoot/SH-aLRT of the MetRS-L split (read from each tree file); + MetRS2 "
            f"(+ NP), the MetRS2 + MetRS-L (+ NP ligases) clade (–, not a clade); + MetRS1, whether MetRS1 + MetRS-L is a clade (n/a in the "
            f"{len(rows) - len(rooted)} runs without outgroups, which are unrooted); + immediate sister, the UFBoot/SH-aLRT of MetRS-L and its "
            f"immediate sister, and the sister ({sis_key}). Circles: filled, UFBoot ≥ 95 and SH-aLRT ≥ 80; open, weaker. Models: "
            + "; ".join(f"{k}, {v.replace(' (PMSF)', ' PMSF')}" for k, v in b["model_names"].items()) + ". Alignment "
            + (b["alignments"][0] if len(b["alignments"]) == 1 else f"{b['alignments'][0]}; rows marked T2, {_and(b['alignments'][1:])}")
            + ". Grey bands: the trees drawn in "
            + _and([f"{v} ({k})" for k, v in dr_.items()]) + "." + conv_txt + "\n")


def d1_txt():
    dc = g("ed6", "d", "d1"); cy = g("ed6", "d", "cys3his")
    pl = dc["placements"]; ch_ = dc["chosen"]
    nm = {"global": "global", "D4": "D4-anchored"}
    acc = lambda v: v["clash_pairs_by_tRNA_region"]["acceptor stem 1-7/66-72"] + v["clash_pairs_by_tRNA_region"]["3' end 73-76"]
    dl = {d_["segment"]: d_ for d_ in dc["domains"]}
    m = dc["met"]["min_dist_all_atoms_A"]; e = dc["d1_to_ecoli"]
    basis = {"total clashes within 5% (tie): fewer anticodon-arm clashes": "the totals are within 5% of each other and its anticodon arm clashes less",
             "fewer protein-tRNA clashes": "it has fewer protein–tRNA clashes"}.get(dc["choice_basis"], dc["choice_basis"])
    return (f"**D**, The model of Fig. 3C in detail: *B. fibrisolvens* DSM 3071 (D1) MetRS-L (WP_242951204.1, {dc['n_res']} aa; native numbering, "
            f"M1 = 1), {dc['model_kind'].split(' (')[0].replace('AlphaFold3 full MSA, no templates', 'AlphaFold3 (full MSA, no templates)')} model "
            f"(mean pLDDT {r1(dc['mean_plddt'])}, pTM {dc['ptm']:.2f}) coloured by "
            f"the structure-based domains (Rossmann N-half {dl['D1_Rossmann_N']['start']}–{dl['D1_Rossmann_N']['end']}, connective peptide "
            f"{dl['D2_insertion']['start']}–{dl['D2_insertion']['end']}, Rossmann C-half with KASSS {dl['D3_Rossmann_C_KMSKS']['start']}–"
            f"{dl['D3_Rossmann_C_KMSKS']['end']}, anticodon-binding domain {dl['D4_Cterm']['start']}–{dl['D4_Cterm']['end']}). tRNA^Met from 2CSX and "
            f"Met from 1F4L placed by superposition (TM-align): tRNA^Met of the *A. aeolicus* MetRS–tRNA^Met crystal structure (PDB 2CSX, chains "
            f"{dc['ref_2CSX']['protein_chain']}/{dc['ref_2CSX']['tRNA_chain']}), a homology placement and not a model of tRNA^Gln; anticodon "
            f"{dc['ref_2CSX']['anticodon_seq']} 34–36 marked. Global superposition on the 2CSX MetRS chain: TM-score {pl['global']['tm_query']:.2f} "
            f"(normalised by the D1 MetRS-L model) / {pl['global']['tm_ref']:.2f} (normalised by 2CSX chain {dc['ref_2CSX']['protein_chain']}), RMSD "
            f"{pl['global']['rmsd']:.1f} Å over {pl['global']['aligned']} residues; D4-anchored: TM-score {pl['D4']['tm_query']:.2f} (normalised by "
            f"D4) / {pl['D4']['tm_ref']:.2f}, RMSD {pl['D4']['rmsd']:.1f} Å over {pl['D4']['aligned']}. Protein–tRNA heavy-atom clashes (< 2.5 Å): "
            f"{pl['global']['clash_pairs_2p5A']} (global) vs {pl['D4']['clash_pairs_2p5A']} (D4-anchored) atom pairs, {acc(pl['global'])} / "
            f"{acc(pl['D4'])} of them at the acceptor stem and 3′ end, {pl['global']['anticodon_arm_clash_pairs']} / "
            f"{pl['D4']['anticodon_arm_clash_pairs']} in the anticodon arm. The {nm[ch_]} placement is shown because {basis}; its anticodon contacts "
            f"the D4 site (R506 {pl[ch_]['anticodon_min_dist_R506_A']:.1f} Å, D652 {pl[ch_]['anticodon_min_dist_D652_A']:.1f} Å; "
            f"{len(pl[ch_]['D4_residues_within_4p5A_of_34_36'])} D4 residues within 4.5 Å of 34–36), and the last modelled 3′ nucleotide "
            f"({pl[ch_]['end_nt']}) is {pl[ch_]['end_nt_min_dist_HIGH_A']:.1f} Å from H31/H34. Met from 1F4L (TM-score {dc['met']['tm_query']:.2f} / "
            f"{dc['met']['tm_ref']:.2f}, RMSD {dc['met']['rmsd']:.1f} Å over {dc['met']['aligned']}) lies {m['N388']:.1f} Å from N388 and "
            f"{m['Y392']:.1f} Å from Y392, {m['D65']:.1f} Å from D65, {m['W344']:.1f} Å from W344, and {m['M23']:.1f} Å from M23 (minimum heavy-atom "
            f"distances; " + _and([f"{k} ({v:.2f} Å)" for k, v in sorted(dc["met"]["overlap_residues_2p5A"].items(), key=lambda x: x[1])])
            + " are in steric overlap with the placed Met, < 2.5 Å, as expected "
            f"for a rigid superposition onto a different pocket). Residue groups are coloured separately: catalytic, pocket N388/Y392, "
            f"D65/W344/M23, and the anticodon site. Predicted metal site in the connective peptide: C167, C172, and C182 Sγ atoms lie "
            f"{cy['SG_SG_A'][0]:.1f}–{cy['SG_SG_A'][1]:.1f} Å apart and H186 Nδ1 is {cy['H186_ND1_to_SG_A']:.1f} Å from the nearest Sγ (pLDDT "
            f"{min(cy['pLDDT']):.0f}–{max(cy['pLDDT']):.0f}), a Cys3His arrangement; the four residues are kept in the KASSS-type representatives ("
            + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in cy['KASSS'].items()) + "). Marked residues: catalytic H31/H34 (HIGH) and K433 (KASSS); pocket N388/Y392; pocket D65, W344, M23; anticodon site R506/D652. "
            f"*E. coli* MetRS equivalents from the structural alignment (the numbering of "
            f"Fig. 3E): H31/H34 = {e['H31']}/{e['H34']}, K433 = {e['K433']}, N388/Y392 = {e['N388']}/{e['Y392']}, D65 = {e['D65']}, W344 = "
            f"{e['W344']}, M23 = {e['M23']}.\n")


if NONP_3A:
    A(f"\n## Figure S{ED['phylogeny']} | MetRS-L phylogeny and structure\n")
    A(placement_txt(g("ed6", "a"), "ed6a"))
    if g("ed6", "b", "status") == "pending":
        A("**B**, Per-run robustness of the MetRS-L placement (MetRS-L monophyly, grouping with MetRS2, grouping with MetRS1, immediate "
          "sister in each of the runs and the no-NP control runs): pending.\n")
    else:
        A(ed6b_txt(g("ed6", "b")))
    rr = g("ed6", "c", "rer")
    A(f"**C**, Relative evolutionary rate (RER) within route-less Atopobiaceae clades: histogram of the median residual of the "
      f"{g('ed6', 'c', 'n_core')} core genes; lines, MetRS-L {rr['MetRSL']['median']} ({ordn(rr['MetRSL']['percentile'])} percentile; "
      f"{rr['MetRSL']['stems']} loss stems faster) and the canonical MetRS {rr['MetRS']['median']} ({ordn(rr['MetRS']['percentile'])} percentile; "
      f"{rr['MetRS']['stems']} stems faster).\n")
    A(d1_txt())
    SLOT("ed6:E")
    SLOT("ed6:F")


# ================================================================ ED spots: replicate experiment, every plate
e7a = g(ED_SPOTS, "a"); _gf = e7a["grid_fit"]; _ph = e7a["photos"]
_day, _hm = _ph["imaged"].split(" ")
A(f"\n## Figure S{ED['spots']} | *glnS1*(ts) spot assay, replicate experiment: every plate\n")
A("**A**, 42 °C; **B**, 30 °C. For each strain and replicate (two transformant colonies of the same plasmid clone per strain), the five "
  "media: 0.2% glucose and 0, 0.002, 0.02, and 0.2% arabinose. Rows as in Fig. 4B, columns 5^0 to 5^−7, tiles as in Fig. 4B. Both "
  "replicates of a strain shared each 15 cm plate (twelve columns: replicate 1, then replicate 2, each with the six constructs; eight rows "
  f"of dilutions). Plates were poured on 2026-12-15, spotted at {_ph['spotted']} and photographed on {_day}, {_hm.replace('-', '–')} "
  f"({_ph['read_h']} h). The spot grid was fitted to each photo with a projective transform (residual "
  f"{_gf['resid_px'][0]:.2f}–{_gf['resid_px'][1]:.2f} px at a spot pitch of {_gf['pitch_px'][0]:.0f}–{_gf['pitch_px'][1]:.0f} px; "
  f"{_gf['n_plates']} plates from {_ph['n_photos']} photos, one a second photo of the same plate). The strain on the label of the AB4135 "
  "42 °C glucose plate was overwritten and is read as AB4135. Per-spot table: "
  f"`experiments/spot_assays/glnS1_2026-12-16/{_ph['read_h']}h/spots.tsv`.\n")

# ================================================================ ED spots: replicate experiment, quantification
e8a, e8b, e8c, e8d = (g(ED_SPOTS_Q, p) for p in "abcd")
_s0 = e8a["spot_5_0_by_condition"]; _q = e8b["quartiles"]
_v14 = e8c["v14_rep1_over_rep2_median_per_plate"]; _oth = e8c["other_constructs_rep1_over_rep2_median_per_plate_30C"]
_med = sorted(v[1] for v in _q.values())
_cn = {"0.2pct_Glc": "glucose", "0pct_Ara": "0% arabinose", "0.002pct_Ara": "0.002% arabinose", "0.02pct_Ara": "0.02% arabinose",
       "0.2pct_Ara": "0.2% arabinose"}
_rp = f4c["replicates"]
_m2 = {s: [v for k in ("V01", "V02") for v, r in zip(g("fig4", "c", k)["5^-2"], _rp) if r.startswith(s)] for s in ("AB4143", "AB4135")}
A(f"\n## Figure S{ED['spots_quant']} | *glnS1*(ts) spot assay, replicate experiment: quantification\n")
A("**A**, Relative spot density along the series at 42 °C on each medium (as in Fig. 4C; points, the four replicates; lines, their mean). "
  "At 5^0, MetRS-L against the vector, catalytic mutant, and canonical MetRS: "
  + "; ".join(f"{_cn[c]} {rng(v['metrsl'])} against {rng(v['controls'])}" for c, v in _s0.items()) + ".\n")
A(f"**B**, 30 °C: relative density of every spot of the five non-GlnRS constructs ({e8b['n_per_construct']} per construct: five media, "
  "four replicates, eight dilutions); boxes, quartiles; whiskers, 1.5× the interquartile range. Medians "
  f"{_med[0]:.2f}–{_med[-1]:.2f}; all spots {rng(e8b['range'])}.\n")
A(f"**C**, The reference. Spot density of *E. coli* GlnRS, replicate 1 against replicate 2, every plate and dilution. The replicate-1 "
  f"column, nearest the edge of the plate, reads lower on {_v14['n_below_1']} of {_v14['n_plates']} plates (ratio of per-plate medians "
  f"{rng(_v14['range'])}), whereas the five other constructs agree between replicates at 30 °C ({rng(_oth['range'])} over "
  f"{_oth['n_plates']} plates). Relative density is therefore taken against the mean of both GlnRS spots of the same plate and dilution "
  "(Fig. 4C, D); the ratio to the same-replicate GlnRS spot is kept in the per-spot table (`rel_density_same_rep`).\n")
A(f"**D**, Strain agreement: relative density of every matched spot (medium, construct, replicate number, dilution) of the five non-GlnRS "
  f"constructs at 42 °C, AB4143 against AB4135 (n = {e8d['n_points']}; Pearson r = {e8d['pearson_r']:.2f}; median absolute difference "
  f"{e8d['median_abs_diff']:.2f}); highlighted, MetRS-L on 0.02% and 0.2% arabinose. On 0.2% arabinose the MetRS-L 5^−2 spots are "
  f"{min(_m2['AB4143']):.2f}–{max(_m2['AB4143']):.2f} in AB4143 and {min(_m2['AB4135']):.2f}–{max(_m2['AB4135']):.2f} in AB4135 "
  "(Fig. 4C).\n")
e8e = g(ED_SPOTS_Q, "e", "metrsl_above_all_controls_5_0_and_5_1")
if set(e8e) != set(_cn):
    raise ValueError(f"S8E: media {sorted(e8e)} differ from the five of the experiment")
A("**E**, Normalization-free check: absolute spot density (not relative to *E. coli* GlnRS) at 42 °C for *E. coli* GlnRS (dotted line, crosses) "
  "and the five other constructs (as in A) at the two densest dilutions, 5^0 and 5^−1; points, the four replicates; lines, their mean. "
  "Replicates in which both MetRS-L constructs (FLAG-tagged and untagged) are denser than each of the three negative controls (vector, catalytic "
  "mutant, canonical MetRS) at both dilutions: "
  + "; ".join(f"{_cn[c]} {v['k']}/{v['n']}" for c, v in e8e.items()) + ".\n")

# ================================================================ ED spots: the first experiment (AB4143, spotted 2026-12-11; was ED7 and Fig 4D)
e9a = g(ED_SPOTS_1, "a"); e9b = g(ED_SPOTS_1, "b"); e9c = g(ED_SPOTS_1, "c"); f9 = e9b["summary"]; f92 = e9b["spot_1e-2_arabinose"]
_ex = e9a["experiment"]
_lm = e9a["late_spot_median_rel_density_42C"]; _aff = e9a["affected_halves_42C"]
_un = [v for k, v in _lm.items() if k not in _aff]
_d = e9c["late_spots_rep1_minus_rep2_median"]
_dun = [v for k, v in _d.items() if f"{k} rep1" not in _aff]
_fp = e9a["v14_footprint_ratio_rep1_over_rep2"]
A(f"\n## Figure S{ED['spots_first']} | First *glnS1*(ts) spot assay ({_ex['strain']})\n")
A(f"**A**, All {({10: 'ten'} | WORDS)[_ex['n_plates']]} plates of the first experiment ({_ex['strain']}, spotted {_ex['spotted']}; 0.2% glucose; 0, 0.002, 0.02 and "
  "0.2% arabinose; 30 °C and 42 °C), each with replicate 1 (left half of the plate) and replicate 2 (right half); rows as in Fig. 4B, "
  "columns a ten-fold series, 10^0 to 10^−5; images resampled onto the fitted spot grid (`experiments/src/spot_assay_quant.py`). The same plasmid clones as in the "
  "replicate experiment; 4 µL per spot on 15 cm LB-spectinomycin (50 µg/mL) plates, photographed 24 h after spotting with the same camera "
  f"(iPhone Air; the replicate experiment: 3 µL, {e7p['read_h']} h). Dashed boxes: the replicate-1 halves of the 42 °C "
  + " and ".join(_cn[a.split(" ")[0]] for a in _aff) + " plates, where the 10^−2 to 10^−5 spots of the five non-GlnRS constructs have a "
  "median relative density of " + " and ".join(f"{_lm[a]:.2f}" for a in _aff) + f", against {min(_un):.3f}–{max(_un):.3f} on every other "
  "plate half. Every construct, the vector included, is affected, and the same cultures agree on the other three plates, so the cause lies in "
  "those plate halves, not in the constructs or the cultures. The agar of these halves was thin and dry; drying concentrates salt, "
  "and the 42 °C block of *glnS1* is clean only on low-salt medium (CGSC, for the *glnS1* strain KL304), so this is a likely cause (not tested). "
  "Spot footprints do not separate the halves: the replicate-1/replicate-2 ratio of the median *E. coli* GlnRS spot diameter is "
  + " and ".join(f"{v:.2f}" for v in _fp["affected"].values())
  + f" on these plates and {_fp['others'][0]:.2f}–{_fp['others'][1]:.2f} on the other {WORDS[_fp['n_plates'] - 2]} (replicate 1 smaller on "
  f"{_fp['n_rep1_smaller']} of {_fp['n_plates']} plates). Scattered colonies off the spot grid on both 0.2% arabinose plates may be "
  "contamination of that medium. Excluded: " + "; ".join(e9a["excluded_spots"]) + " (crossed out on the plate).\n")
A(f"**B**, Spot density relative to the *E. coli* GlnRS spot of the same plate, replicate, and dilution, for the 10^−1 spot at 42 °C "
  "(points, the replicates; lines, their mean; the two affected halves of A left out). With 0.002–0.2% arabinose, MetRS-L spots (with or "
  f"without FLAG) reach {rng(f9['metrsl_arabinose'])} of the GlnRS density, against {rng(f9['vector_arabinose'])} for the vector, "
  f"{rng(f9['dead_arabinose'])} for the catalytic mutant, and {rng(f9['canonical_arabinose'])} for canonical MetRS; on glucose or without "
  f"arabinose all five lie between {f9['all_off'][0]:.2f} and {f9['all_off'][1]:.2f}. At 10^−2 the MetRS-L spots ({rng(f92['metrsl'])}) "
  f"are close to the controls (vector {rng(f92['vector'])}; catalytic mutant, and canonical MetRS {rng(f92['dead_and_canonical'])}). Unlike the "
  "replicate experiment (Fig. 4D), 0.002% arabinose already raised the MetRS-L spots here.\n")
A(f"**C**, Relative density (as in B) of every spot of the five non-GlnRS constructs at 42 °C, replicate 1 against replicate 2 "
  f"(n = {e9c['n_points']}); dark points, the glucose and 0.2% arabinose plates. Median difference (replicate 1 − replicate 2) over the "
  f"10^−2 to 10^−5 spots: " + ", ".join(f"{_d[k]:.2f} ({_cn[k]})" for k in _d if f"{k} rep1" in _aff)
  + f"; {min(_dun):.2f}–{max(_dun):.2f} on the other plates.\n")

_L2 = []
for x_ in L:
    if isinstance(x_, str) and x_.startswith("\x00SLOT "):
        k_ = x_[6:-1]
        if k_ not in MOVED:
            raise ValueError(f"legend slot {k_!r} has no paragraph")
        _L2 += MOVED.pop(k_)
    else:
        _L2.append(x_)
if MOVED:
    raise ValueError(f"moved legend paragraphs without a slot: {sorted(MOVED)}")
L[:] = _L2
_txt = md_taxa("\n".join(L) + "\n")
# guard: a legend string that missed its f-prefix leaks template text such as "{g(" into LEGENDS.md
_bad = [m.group(0) for m in re.finditer(r"\{[^{}\n]{0,120}\}|[{}]", _txt)]
if _bad:
    raise ValueError(f"LEGENDS.md would contain unformatted template text / stray braces: {_bad[:5]}")
# text rules: 'high-quality' spelled out (no 'HQ'); 'high-quality species representatives' said
# once per caption, at its first 'high-quality'; bold only for 'Figure N |' headings and panel letters
for sec in re.split(r"\n(?=## )", _txt):
    if not sec.startswith("## "):
        continue
    head = sec.split("\n", 1)[0]
    body = sec.split("\n", 1)[1] if "\n" in sec else ""
    if re.search(r"\bHQ\b", head + body):
        raise ValueError(f"{head}: 'HQ' in the legend; write 'high-quality'")
    nhq = body.count("high-quality")
    if nhq and (body.count(HQ1) != 1 or body.find(HQ1) != body.find("high-quality")):
        raise ValueError(f"{head}: '{HQ1}' must appear once, at the first 'high-quality' ({body.count(HQ1)} times; {nhq} 'high-quality')")
    bold = [b for b in re.findall(r"\*\*([^*]+)\*\*", body) if not re.fullmatch(r"[A-L]", b)]
    if bold:
        raise ValueError(f"{head}: bold text other than panel letters: {bold[:3]}")
# list the supplementary sections in S order (the code computes ed3 before ed4, but ed4 is Figure S3)
_secs = re.split(r"\n(?=## )", _txt)
_si = [i for i, s_ in enumerate(_secs) if re.match(r"## Figure S\d+ ", s_)]
_ss = sorted((_secs[i] for i in _si), key=lambda s_: int(re.match(r"## Figure S(\d+)", s_).group(1)))
for i, s_ in zip(_si, _ss):
    _secs[i] = s_
_txt = "\n".join(_secs)
open(os.path.join(FIGDIR, "LEGENDS.md"), "w").write(_txt)

src = pd.concat([pd.read_csv(os.path.join(OUTDIR, f"sources_{f}.tsv"), sep="\t") for f in FIGS]).drop_duplicates()
UP = lambda k: k.upper() if len(str(k)) == 1 else k            # panel letters are capitals in the human-facing tables (restyle 2026-12-08)
src["panel"] = src.panel.astype(str).map(UP)
src["reproduce"] = "./reproduce_panel.sh " + src.figure.astype(str) + " " + src.panel.astype(str)   # entry point per panel (script = registering function)
src.to_csv(os.path.join(FIGDIR, "SOURCES.tsv"), sep="\t", index=False)
chk = pd.concat([pd.read_csv(os.path.join(OUTDIR, f"checks_{f}.tsv"), sep="\t") for f in FIGS])
# disagreements whose claim strings are superseded: resolved, with the pointer to where the current value lives (figure audit 2026-12-08;
# letters as of the current revision)
RESOLVED = [
    ("fig3", "e", "invariant N/Y/F", "resolved: the draft text and tables already drop Y260F (figure audit 2026-12-08)"),
    ("ed5", "i", "98.7%", "resolved: the draft text and tables use 98.1% (1,935/1,973, TIGR00398 >= TC), as computed here"),
    ("ed3", "a", "0.951-0.971", "resolved: draft text now gives 0.951-0.997 (figure audit 2026-12-08)"),
    ("ed5", "b", "383/383", "resolved: legend and draft text give both values (strict 381/383, relaxed 383/383)"),
]


def _status(r):
    if str(r.agrees) == "True":
        return "agrees"
    for f_, p_, key, note in RESOLVED:
        if r.figure == f_ and r.panel == p_ and key in str(r.claim):
            return note
    return "open"


chk["status"] = [_status(r) for r in chk.itertuples()]
chk["panel"] = chk.panel.astype(str).map(UP)
chk.to_csv(os.path.join(OUTDIR, "crosschecks.tsv"), sep="\t", index=False)
nd = int((chk.agrees.astype(str) == "False").sum()); no = int((chk.status == "open").sum())
print(len(src), "source rows;", len(chk), "cross-checks;", nd, "disagree;", nd - no, "resolved;", no, "open")
for r in chk[chk.status == "open"].itertuples():
    print("  OPEN:", r.figure, r.panel, "|", str(r.claim)[:120], "|", str(r.recomputed)[:120])
print(chk[chk.agrees.astype(str) == "False"][["figure", "panel", "claim", "recomputed"]].to_string())
