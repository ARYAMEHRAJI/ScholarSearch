"""ساخت گزارش report.pdf از روی خروجی‌های واقعی اجرا (summary.json و results.json)."""
import json
import os

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

styles = getSampleStyleSheet()
small = ParagraphStyle("small", parent=styles["BodyText"], fontSize=7.5, leading=9)
normal = ParagraphStyle("normal", parent=styles["BodyText"], fontSize=9, leading=12)


def make_table(rows, headers, font=7):
    data = [headers] + [[x if isinstance(x, Paragraph) else str(x) for x in r] for r in rows]
    t = Table(data, repeatRows=1)
    t.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), font),
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return t


def p(text):
    return Paragraph(text, normal)


def h(text):
    return Paragraph(text, styles["Heading2"])


def build_report(out_dir="outputs", path="report.pdf"):
    s = json.load(open(os.path.join(out_dir, "summary.json"), encoding="utf-8"))
    p0, p1, p2, p3, p4, p5 = s["part0"], s["part1"], s["part2"], s["part3"], s["part4"], s["part5"]
    story = []
    story.append(Paragraph("ScholarSearch - Practical Assignment 1 Report", styles["Title"]))
    story.append(Paragraph("Arya Mehraji &nbsp;&nbsp;|&nbsp;&nbsp; Student ID: 401152588", styles["Heading3"]))
    story.append(p("This report gives the results of running the notebook on the real data. All numbers come from that run."))

    # ---------- بخش صفر ----------
    story.append(h("Part 0: Data audit and cleaning"))
    rows = [
        ["Rows in data.csv", p0["raw_rows"]],
        ["Rows with values in the unnamed 4th/5th column", p0["rows_with_extra_columns"]],
        ["Mis-parsed titles repaired", len(p0["repaired_titles"])],
        ["Rows whose extra columns were side data (ignored)", p0["extra_columns_ignored"]],
        ["Abstracts cut off in the middle", len(p0["truncated_abstracts"])],
        ["Same paper listed twice", len(p0["same_paper_twice"])],
        ["One id shared by two different papers", len(p0["shared_id_different_papers"])],
        ["Documents kept", p0["documents"]],
        ["Documents without abstract", p0["empty_abstracts"]],
        ["All 60 relevant papers kept", p0["relevant_kept"]],
    ]
    story.append(make_table(rows, ["item", "count"], 8))
    story.append(Spacer(1, 4))
    story.append(p("<b>0.1 Malformed rows.</b> 27 rows have values in the unnamed columns. In 21 of them the extra columns "
                   "contain lists of paper ids (side data, probably related papers), so I ignored those columns and kept the row. "
                   "In 6 rows the title contained a comma and was stored without quotes, so the rest of the title moved into the "
                   "abstract column. I repaired these by joining the two pieces with a comma; their abstract was empty. "
                   "In 3 rows the abstract was stored without quotes and had a comma, so it is cut off at that comma. "
                   "The missing text is not in the file, so I kept the part that is there."))
    story.append(p("<b>0.2 Duplicates.</b> (a) paper 2a6f7f0d... (YOLOv4) appears twice with the same title and abstracts "
                   "that differ only by a trailing space. I kept the first copy. (b) id fa57e1cb... is used by two different "
                   "papers with different titles. I kept both papers, each with its own docID. Neither policy removes a paper "
                   "from validation.json."))
    story.append(p("<b>0.3 Missing abstracts.</b> " + str(p0["empty_abstracts"]) + " papers have only a title. They add nothing "
                   "to the abstract index, so abstract-only searches can never return them. In fielded search, a query without "
                   "a field prefix can still find them through the title. Their document length is only the title length, which "
                   "the ranked models of the next assignment must handle, for example with length normalization."))
    story.append(p("<b>0.4</b> Each kept paper got a docID from 0 to " + str(p0["documents"] - 1) + " in file order, and the "
                   "docID to paperId map is saved with the index. <b>0.5</b> One key in validation.json (\"deep neural network \") "
                   "has a trailing space; query keys are stripped when the file is loaded."))

    # ---------- بخش یک ----------
    story.append(h("Part 1: Preprocessing, stopwords, Zipf and Heaps"))
    story.append(p("The tokenizer is a regular expression [a-z0-9]+ after NFKC normalization, case folding and removing "
                   "apostrophes. Hyphens split words, so Super-resolution gives super and resolution, and SARS-CoV-2 gives "
                   "sars, cov, 2. Positions are counted before stopword removal."))
    for name in ["S1", "S2"]:
        words = ", ".join(w + " (" + str(c) + ")" for w, c in p1[name])
        story.append(Paragraph("<b>" + name + " stopwords (" + str(len(p1[name])) + "):</b> " + words, small))
        story.append(Spacer(1, 3))
    rows = []
    for query, surv in p1["survival"].items():
        rows.append([Paragraph(query, small)] + [Paragraph(" ".join(surv[n]), small) for n in ["S0", "S1", "S2", "S3"]])
    story.append(make_table(rows, ["query", "S0", "S1", "S2", "S3"]))
    story.append(Spacer(1, 4))
    story.append(p("<b>Choice: S3 (NLTK list, " + str(p1["S3_size"]) + " words).</b> S1 removes model and based, and S2 removes "
                   "model, learning, network, data, analysis and detection, which are important query words. S3 only removes "
                   "function words like on, of, and and for, and keeps all content words of the six queries. S0 keeps everything "
                   "but makes the index larger."))
    v = p1["vocab_sizes"]
    story.append(make_table([["no normalization", v["none"]], ["Porter stemmer", v["porter"]], ["WordNet lemmatizer", v["wordnet"]]],
                            ["method", "vocabulary size"], 8))
    story.append(Spacer(1, 4))
    story.append(make_table(p1["examples"], ["word", "Porter", "WordNet"], 8))
    story.append(Spacer(1, 4))
    story.append(p("There are " + str(p1["titles_networks"]) + " titles with 'networks' and " + str(p1["titles_network"]) +
                   " titles with 'network'. With Porter, " + str(p1["porter_match"]) + " titles match network, and with WordNet " +
                   str(p1["lemma_match"]) + ". Both map networks to network, so the query deep neural network matches titles "
                   "with networks. I chose Porter because it gives the smallest vocabulary and also matches word forms like "
                   "detection/detect."))
    story.append(p("Heaps fit: k = " + str(round(p1["heaps_k"], 3)) + ", b = " + str(round(p1["heaps_b"], 4)) +
                   " (T = " + str(p1["tokens"]) + " tokens, M = " + str(p1["surface_vocab"]) + ")."))
    img = Table([[Image(os.path.join(out_dir, "zipf.png"), width=80 * mm, height=60 * mm),
                  Image(os.path.join(out_dir, "heaps.png"), width=80 * mm, height=60 * mm)]])
    story.append(img)

    # ---------- بخش دو ----------
    story.append(h("Part 2: SPIMI budget sweep"))
    rows = []
    for budget, r in p2["sweep"].items():
        rows.append([budget, r["title_blocks"], r["abstract_blocks"], r["blocks"], r["bytes"],
                     round(r["build_time"], 2), round(r["merge_time"], 2), r["same_as_reference"]])
    story.append(make_table(rows, ["budget", "title blocks", "abstract blocks", "blocks", "bytes written", "build s", "merge s", "equal to reference"]))
    story.append(Spacer(1, 4))
    story.append(p("The budget is the maximum number of postings (term-document pairs) kept in memory. Title and abstract "
                   "are indexed separately. A block is written when the budget is reached, and the blocks are merged with a "
                   "heapq k-way merge that reads each block line by line with a 4096 byte buffer. Postings lists are simple "
                   "lists, which grow by doubling in Python. For all three budgets the merged index was identical to the "
                   "in-memory reference index for both fields."))
    story.append(p("Heaps prediction: for the surface vocabulary the fit predicts " + str(round(p2["predicted_surface"])) +
                   " terms and the real value is " + str(p1["surface_vocab"]) + ", which is close. For the indexed tokens after "
                   "stopword removal and stemming (" + str(p2["tokens_indexed"]) + " tokens) the fit predicts " +
                   str(round(p2["predicted_indexed"])) + " terms, but the index has " + str(p2["observed_index_terms"]) +
                   " distinct stems. The prediction is higher because the fit was made before stopword removal and stemming."))

    # ---------- بخش سه ----------
    story.append(h("Part 3: Compression"))
    story.append(make_table([[k, v] for k, v in p3["dictionary_sizes"].items()], ["dictionary layout (union of both fields)", "bytes"], 8))
    story.append(Spacer(1, 4))
    story.append(p(str(p3["long_terms"]) + " terms are longer than 20 bytes, so the fixed-width baseline would cut them. "
                   "Sizes follow the notebook conventions: 4 bytes df, 4 bytes postings pointer, and pointers wide enough "
                   "for the string. All lookups were checked and are correct: " + str(p3["lookup_ok"]) + "."))
    rows = []
    for name, r in p3["k_sweep"].items():
        if "bytes" in r:
            rows.append([name, r["bytes"], r["lookups"], round(r["lookup_seconds"], 4)])
    story.append(make_table(rows, ["layout", "bytes", "lookups", "seconds"], 8))
    story.append(Spacer(1, 4))
    rows = []
    for k in [4, 8, 16]:
        w = p3["k_sweep"]["k" + str(k) + "_work"]
        rows.append([k, w["comparisons"], w["front_decoded_chars"]])
    story.append(make_table(rows, ["k", "comparisons for looking up all terms", "characters decoded (front coding)"], 8))
    story.append(Spacer(1, 4))
    story.append(p("A larger k means fewer block pointers, so the dictionary gets smaller (blocked: 397,240 bytes for k=4 "
                   "and 383,443 for k=16). But each block is longer, so the linear scan inside the block does more comparisons "
                   "(371,985 for k=4 and 470,129 for k=16), and front coding must decode more characters. The measured times "
                   "are almost the same because Python overhead hides the difference, so I counted the work instead. "
                   "For front coding, k=16 is a little larger than k=8, because the prefix is shared with the first term of "
                   "the block and long blocks share less."))
    rows = []
    for field in ["title", "abstract"]:
        for codec in ["raw", "vb", "gamma"]:
            r = p3["postings"][field + "_" + codec]
            b = p3["bits"][field + "_" + codec]
            rows.append([field, codec, r["bytes"], round(r["decode_time"], 3), round(b[0], 2), round(b[1], 2)])
    story.append(make_table(rows, ["field", "codec", "bytes", "decode s", "bits/doc gap", "bits/position gap"], 8))
    story.append(Spacer(1, 4))
    story.append(p("Round trip decode(encode(x)) = x was checked for every postings list: " +
                   ", ".join(c + ": " + str(p3["round_trip"][c]["round_trip"]) + " (" + str(p3["round_trip"][c]["lists_checked"]) + " lists)"
                             for c in ["raw", "vb", "gamma"]) + ". In gamma, doc gaps and position gaps are stored as gap + 1, "
                   "because the first docID or position can be 0. Gamma is the smallest in total, but VB is faster to decode, "
                   "and for abstract doc gaps and position gaps VB even uses fewer bits than gamma. I stored the index with VB "
                   "for both docIDs and positions because queries decode faster and the size is still much smaller than raw."))
    story.append(p("save_index writes dictionary.bin and one postings file per field. load_index reads the dictionary and "
                   "decodes a postings list only when a query needs it. The loaded index gave exactly the same results as the "
                   "in-memory index on all six validation queries (AND form): " + str(p3["loaded_same"]) + "."))

    # ---------- بخش چهار ----------
    story.append(PageBreak())
    story.append(h("Part 4: Boolean, phrase and fielded search"))
    story.append(p("The parser is a recursive-descent parser with precedence NOT &gt; AND &gt; OR. It supports parentheses, "
                   "implicit AND, phrases, /k proximity and the prefixes title: and abstract:. Stopwords in a Boolean query "
                   "are ignored. Phrase and proximity are checked inside one field, so a phrase never crosses the title/abstract "
                   "boundary."))
    for field in ["title", "abstract", "both"]:
        story.append(Paragraph("<b>Field: " + field + "</b>", normal))
        story.append(make_table(p4["tables"][field], ["query", "form", "results", "P", "R", "F1"], 6.5))
        story.append(Spacer(1, 4))
    story.append(Paragraph("<b>Custom queries</b>", normal))
    story.append(make_table([[Paragraph(r[0].replace("<", "&lt;"), small), r[1], r[2]] for r in p4["custom"]],
                            ["query", "results", "first paperIds"], 7))

    # ---------- بخش پنج ----------
    story.append(h("Part 5: Tolerant retrieval"))
    story.append(make_table([[k, v] for k, v in p5["single"].items()], ["pattern", "matches (permuterm = kgram = brute force)"], 8))
    story.append(Spacer(1, 4))
    story.append(p("Permuterm and k-gram returned the same terms as the brute-force scan for all 8 patterns. "
                   "The permuterm index has " + str(p5["permuterm_rotations"]) + " rotations (about " + str(p5["permuterm_size"]) +
                   " characters), and the k-gram index has " + str(p5["kgrams"]) + " 3-grams (about " + str(p5["kgram_size"]) +
                   " characters). The permuterm index is bigger because every rotation of every word is stored."))
    rows = []
    for w in p5["wildcard"]:
        slots = ", ".join(s + ":" + str(n) for s, n, note in w["slots"])
        rows.append([w["query_id"], Paragraph(w["query"], small), Paragraph(slots, small), w["results"],
                     round(w["precision"], 3), round(w["recall"], 3), round(w["F1"], 3)])
    story.append(make_table(rows, ["id", "wildcard query", "slot expansions (0 = stopword skipped)", "results", "P", "R", "F1"], 7))
    story.append(Spacer(1, 4))
    story.append(p("Spelling correction: 300 synthetic pairs were made by changing one letter of a frequent word with a random "
                   "deletion, insertion, substitution or transposition (seed 42): " +
                   ", ".join(k + " " + str(v) for k, v in p5["training_ops"].items()) + ". Candidates have 3-gram Jaccard "
                   "&gt;= tau and Damerau-Levenshtein distance &lt;= 2, and are ranked by log P(x|w) + lambda log P(w) with "
                   "add-1 smoothing. tau = 0.2 and lambda = 1 were used. Word-level accuracy on the 6 noisy queries: " +
                   str(p5["fixed_words"]) + "/" + str(p5["wrong_words"]) + " = " + str(round(p5["accuracy"], 3)) + "."))
    story.append(p("Miscorrections: " + "; ".join(a + " -> " + b + " (expected " + c + ")" for a, b, c in p5["miscorrections"]) +
                   ". In both cases the plural form is more frequent in the collection, so the prior P(w) chose the plural. "
                   "Because the index uses stemming, model/models and network/networks become the same index term, so the "
                   "search results were not hurt."))
    story.append(p("For the transpositions nueral/neural and netwrok/network, plain Levenshtein gives 2 but Damerau-Levenshtein "
                   "gives 1. For nueral, " + str(p5["lev_compare"][0][3]) + " other words (mural, nepal, neutral, rural, tural) have "
                   "Levenshtein distance 2 or less, so plain Levenshtein cannot prefer neural."))
    rows = [[p5["lambdas"][i]] + [round(x, 3) for x in p5["grid"][i]] for i in range(len(p5["lambdas"]))]
    story.append(make_table(rows, ["lambda"] + ["tau=" + str(t) for t in p5["taus"]], 8))
    story.append(Image(os.path.join(out_dir, "correction_tau_lambda.png"), width=110 * mm, height=80 * mm))
    story.append(p("Accuracy on the synthetic pairs grows with lambda, so the prior helps. It drops when tau gets bigger than "
                   "about 0.2, because the right candidate is filtered out."))
    story.append(make_table(p5["robust"], ["query", "version", "results", "P", "R", "F1"], 6.5))
    story.append(Spacer(1, 4))
    story.append(p("The raw noisy queries return nothing, because AND fails if one word is misspelled. After correction, all "
                   "six queries give the same results as the clean queries, so correction recovered all of the loss. The two "
                   "miscorrections did not hurt because of stemming. Wildcard expansion can raise recall when the pattern also "
                   "matches related forms (for example net* also matches networks), and can lower recall when the pattern is "
                   "narrower than the word forms that relevant papers use. Here wildcard results were almost the same as the "
                   "clean AND results."))

    # ---------- بحث ----------
    story.append(h("Discussion: limits of Boolean retrieval"))
    story.append(p("AND returns few documents: for long queries like 'Super-resolution microscopy and fluorescent probes' it "
                   "works well, but for 'Object Detection' over both fields it returns 147 documents with precision 0.068. "
                   "OR returns too many documents: for every query the OR form returns hundreds or thousands of documents "
                   "and precision is below 0.1, although recall is usually 1. Phrase search is precise but often misses relevant "
                   "papers, for example the phrase form of 'Applications of multivariate data analysis for food' finds almost "
                   "nothing relevant. The clearest examples are 'Object Detection' and 'deep neural network', where AND over "
                   "both fields has recall 1 but very low precision, and OR adds even more unrelated papers."))
    story.append(p("Boolean results are also not ordered, so the user cannot see which documents are better. Ranked models "
                   "in the next assignment can use term frequency and document frequency from this index to order results."))

    doc = SimpleDocTemplate(path, pagesize=A4, rightMargin=15 * mm, leftMargin=15 * mm, topMargin=15 * mm, bottomMargin=15 * mm)
    doc.build(story)
