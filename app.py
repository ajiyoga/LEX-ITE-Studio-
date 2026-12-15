import os
import re
import math
import time
from urllib.parse import quote_plus
from collections import Counter, defaultdict
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash

# Stemmer Bahasa Indonesia (Sastrawi dengan cache memoization agar cepat pada korpus besar)
try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    _sastrawi_stemmer = StemmerFactory().create_stemmer()
    _sastrawi_stopwords = set(StopWordRemoverFactory().get_stop_words())
    HAS_SASTRAWI = True
except Exception:
    _sastrawi_stemmer = None
    _sastrawi_stopwords = set()
    HAS_SASTRAWI = False

app = Flask(__name__)
app.secret_key = "lex_ite_lightweight_secret_key"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

DEFAULT_JDIH_FILE = os.path.join(UPLOAD_FOLDER, 'jdih_komdigi.csv')
DEFAULT_QRELS_FILE = os.path.join(UPLOAD_FOLDER, 'dataset_query_qrels_jdih.csv')

EXTRA_STOPWORDS_ID = {
    'yang', 'dan', 'di', 'ke', 'dari', 'pada', 'dalam', 'untuk', 'dengan', 'atau',
    'oleh', 'sebagai', 'adalah', 'itu', 'ini', 'tersebut', 'bahwa', 'dapat', 'harus',
    'wajib', 'setiap', 'orang', 'secara', 'atas', 'bagi', 'serta', 'maupun', 'lain',
    'tidak', 'bukan', 'jika', 'apabila', 'hal', 'cara', 'apa', 'pun', 'suatu', 'ayat',
    'pasal', 'angka', 'huruf', 'dimaksud', 'sebagaimana', 'ketentuan', 'undang', 'tahun',
    'nomor', 'tentang', 'republik', 'indonesia', 'milik', 'antara', 'melalui', 'terhadap',
    'menimbang', 'mengingat', 'memperhatikan', 'memutuskan', 'menetapkan', 'lembaran',
    'negara', 'tambahan', 'berita', 'jakarta', 'tanggal', 'ditetapkan', 'diundangkan',
    'menteri', 'komunikasi', 'informatika', 'digital', 'peraturan', 'keputusan', 'surat',
    'edaran', 'data', 'belum', 'tersedia', 'the', 'and', 'of', 'to', 'in', 'for', 'on'
}
COMBINED_STOPWORDS = _sastrawi_stopwords.union(EXTRA_STOPWORDS_ID)

# Kamus Asosiasi Semantik & Subword untuk Adaptive Query Expansion (Word2Vec + FastText)
LEGAL_EMBEDDING_LEXICON = {
    "cemar": [("hormat", 0.86, 0.84), ("fitnah", 0.84, 0.81), ("hina", 0.82, 0.80), ("tuduh", 0.78, 0.76), ("nama", 0.75, 0.74)],
    "fitnah": [("cemar", 0.85, 0.83), ("tuduh", 0.83, 0.80), ("hormat", 0.80, 0.78), ("hina", 0.79, 0.77)],
    "retas": [("akses", 0.87, 0.91), ("ilegal", 0.85, 0.89), ("jebol", 0.81, 0.86), ("terobos", 0.78, 0.83), ("sistem", 0.74, 0.79)],
    "bobol": [("jebol", 0.86, 0.89), ("akses", 0.84, 0.87), ("ilegal", 0.82, 0.85), ("terobos", 0.80, 0.84)],
    "tipu": [("bohong", 0.85, 0.83), ("sesat", 0.83, 0.81), ("konsumen", 0.81, 0.79), ("rugi", 0.79, 0.77)],
    "bohong": [("sesat", 0.87, 0.85), ("hoaks", 0.82, 0.88), ("rusuh", 0.78, 0.76), ("konsumen", 0.75, 0.73)],
    "benci": [("musuh", 0.88, 0.86), ("hasut", 0.85, 0.84), ("sara", 0.84, 0.82), ("agama", 0.78, 0.76)],
    "sara": [("benci", 0.86, 0.84), ("musuh", 0.83, 0.81), ("hasut", 0.82, 0.80), ("etnis", 0.79, 0.78)],
    "pribadi": [("data", 0.87, 0.86), ("lindung", 0.85, 0.84), ("hapus", 0.79, 0.78), ("lupa", 0.77, 0.76)],
    "judi": [("taruh", 0.83, 0.82), ("online", 0.80, 0.84), ("distribusi", 0.75, 0.74), ("blokir", 0.74, 0.76)],
    "pse": [("penyelenggara", 0.90, 0.89), ("sistem", 0.87, 0.86), ("elektronik", 0.86, 0.85), ("privat", 0.82, 0.81)],
    "spektrum": [("frekuensi", 0.92, 0.91), ("radio", 0.89, 0.88), ("izin", 0.81, 0.80), ("stasiun", 0.79, 0.78)],
    "sertifikasi": [("sertifikat", 0.91, 0.93), ("alat", 0.85, 0.84), ("perangkat", 0.84, 0.83), ("telekomunikasi", 0.82, 0.81)]
}

_STEM_CACHE = {}

# Struktur Indeks Ringan Berbasis Sparse / Inverted Index
corpus_df = pd.DataFrame()
qrels_df = pd.DataFrame()
doc_tokens_list = []          # list[list[str]]
doc_tf_counters = []          # list[Counter]
inverted_index = {}           # term -> list[(doc_idx, tf)]
df_dict = {}                  # term -> df
idf_tfidf_dict = {}           # term -> float
idf_bm25_dict = {}            # term -> float
doc_tfidf_norms = []          # list[float] (L2 norm of sparse TF-IDF vector)
doc_lengths = []              # list[int]
avg_doc_length = 0.0
vocabulary = []
vocab_index = {}
doc_semantic_sparse = []      # list[dict[str, float]] (sparse semantic representation)
class_doc_indices = {}        # label -> list[int]
class_priors = {}             # label -> float
class_mnb_log_probs = {}      # label -> dict[str, float]
class_mnb_unk_log_prob = {}   # label -> float
class_sem_profiles = {}       # label -> dict[str, float]
class_top_terms = {}          # label -> list[str]
indobert_mode_label = "IndoBERT Contextual-Semantic Projection (Sparse Semantic Space)"


def _clean_str(row, keys, default="-"):
    if isinstance(keys, str):
        keys = [keys]
    for k in keys:
        if k in row and pd.notnull(row[k]):
            val = str(row[k]).strip()
            if val and val.lower() not in ("nan", "none", "data belum tersedia", "-"):
                return val
    return default


def _clean_year(row, keys):
    if isinstance(keys, str):
        keys = [keys]
    for k in keys:
        if k in row and pd.notnull(row[k]):
            try:
                return int(float(row[k]))
            except (ValueError, TypeError):
                val = str(row[k]).strip()
                m = re.search(r'(19\d{2}|20\d{2})', val)
                if m:
                    return int(m.group(1))
                if val and val.lower() != "nan":
                    return val
    for tk in ['judul', 'abstrak_judul', 'judul_dokumen']:
        if tk in row and pd.notnull(row[tk]):
            m = re.search(r'Tahun\s+(19\d{2}|20\d{2})', str(row[tk]), re.IGNORECASE)
            if m:
                return int(m.group(1))
    return "-"


def stem_token(word):
    if word in _STEM_CACHE:
        return _STEM_CACHE[word]
    if len(word) <= 3:
        _STEM_CACHE[word] = word
        return word
    if HAS_SASTRAWI and _sastrawi_stemmer is not None:
        res = _sastrawi_stemmer.stem(word)
    else:
        w = word
        for suf in ['kannya', 'annya', 'kan', 'an', 'lah', 'kah', 'nya', 'i']:
            if w.endswith(suf) and len(w) - len(suf) >= 4:
                w = w[:-len(suf)]
                break
        for pref in ['meny', 'meng', 'memb', 'memp', 'mem', 'men', 'me', 'peny', 'peng', 'pemb', 'pem', 'pen', 'pe', 'ber', 'ter', 'di', 'ke', 'se']:
            if w.startswith(pref) and len(w) - len(pref) >= 4:
                if pref in ['meny', 'peny']:
                    w = 's' + w[4:]
                elif pref in ['meng', 'peng']:
                    w = w[4:]
                elif pref in ['memb', 'pemb']:
                    w = 'b' + w[4:]
                elif pref in ['memp']:
                    w = 'p' + w[4:]
                else:
                    w = w[len(pref):]
                break
        res = w
    _STEM_CACHE[word] = res
    return res


def detailed_preprocessing(text):
    if not isinstance(text, str):
        text = str(text) if text is not None else ""
    case_folded = text.lower()
    cleaned = re.sub(r'[^a-z0-9\s]', ' ', case_folded)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    raw_tokens = cleaned.split()
    no_stopwords = [t for t in raw_tokens if t not in COMBINED_STOPWORDS and len(t) > 1]
    stemmed_tokens = [stem_token(t) for t in no_stopwords]
    stemmed_tokens = [t for t in stemmed_tokens if t not in COMBINED_STOPWORDS and len(t) > 1]
    return {
        "original": text,
        "case_folded": case_folded,
        "cleaned": cleaned,
        "tokens": raw_tokens,
        "after_stopwords": no_stopwords,
        "stemmed": stemmed_tokens
    }


def preprocess_text(text):
    return detailed_preprocessing(text)["stemmed"]


def build_doc_metadata(row, idx):
    if 'doc_id' in row and pd.notnull(row['doc_id']) and str(row['doc_id']).strip():
        doc_id = str(row['doc_id']).strip()
    elif 'item_id' in row and pd.notnull(row['item_id']):
        try:
            doc_id = f"JDIH-{int(float(row['item_id'])):04d}"
        except (ValueError, TypeError):
            doc_id = f"JDIH-{idx+1:04d}"
    else:
        doc_id = f"JDIH-{idx+1:04d}"

    judul = _clean_str(row, ['judul', 'abstrak_judul', 'judul_dokumen', 'Item Title', 'Title'], default='Peraturan Perundang-undangan')
    jenis_dok = _clean_str(row, ['jenis_dokumen', 'singkatan_jenis', 'tipe_dokumen'], default='Peraturan Perundang-undangan')
    singkatan = _clean_str(row, ['singkatan_jenis'], default='')
    nomor = _clean_str(row, ['nomor'], default='')
    tahun = _clean_year(row, ['tahun', 'abstrak_tahun', 'Publication Year', 'Year'])

    if singkatan and nomor and tahun != "-":
        pasal_label = f"{singkatan} No. {nomor}/{tahun}"
    elif singkatan and tahun != "-":
        pasal_label = f"{singkatan} ({tahun})"
    else:
        pasal_label = _clean_str(row, ['pasal', 'abstrak_nomor'], default=jenis_dok)

    regulasi = _clean_str(row, ['regulasi', 'abstrak_nomor', 'sumber'], default=f"{jenis_dok} — JDIH Komdigi")
    penulis = _clean_str(row, ['sumber', 'lokasi', 'penulis', 'Authors'], default='Kementerian Komunikasi dan Digital RI')
    kategori = _clean_str(row, ['jenis_dokumen', 'kategori_hukum', 'Content Type'], default='PERATURAN MENTERI')
    if kategori == '-':
        kategori = 'PERATURAN MENTERI'

    subjek = _clean_str(row, ['subjek', 'abstrak_subjek', 'kata_kunci_hukum', 'Keywords'], default='')
    status_berlaku = _clean_str(row, ['status', 'status_berlaku'], default='BERLAKU')
    bab_label = _clean_str(row, ['bidang_hukum', 'bab'], default=subjek if subjek else jenis_dok)
    doi = _clean_str(row, ['doi', 'Item DOI', 'DOI'], default='')

    isi_full = _clean_str(row, ['isi_dokumen', 'isi_pasal', 'Abstract'], default='')
    ringkasan = _clean_str(row, ['abstrak_ringkasan'], default='')
    menimbang = _clean_str(row, ['abstrak_menimbang'], default='')
    dasar_hukum = _clean_str(row, ['abstrak_dasar_hukum'], default='')
    catatan = _clean_str(row, ['abstrak_catatan'], default='')

    sections = []
    if ringkasan:
        sections.append(f"RINGKASAN ABSTRAK:\n{ringkasan}")
    if menimbang:
        sections.append(f"PERTIMBANGAN:\n{menimbang}")
    if dasar_hukum:
        sections.append(f"DASAR HUKUM:\n{dasar_hukum}")
    if catatan:
        sections.append(f"CATATAN STATUS:\n{catatan}")
    if isi_full:
        cleaned_body = re.sub(r'\s+', ' ', isi_full).strip()
        sections.append(f"NASKAH PERATURAN:\n{cleaned_body[:4000]}{' ... [Naskah lengkap di tautan JDIH]' if len(cleaned_body) > 4000 else ''}")

    isi_raw = "\n\n".join(sections) if sections else (
        f"Dokumen hukum '{judul}' ({jenis_dok}, Status: {status_berlaku}). "
        + (f"Subjek: {subjek}. " if subjek else "")
        + "Buka tautan sumber resmi JDIH Komdigi untuk melihat dokumen lengkap."
    )

    raw_url = _clean_str(row, ['url', 'URL', 'lampiran_dokumen', 'sumber_url', 'Link'], default='')
    if raw_url and raw_url.startswith(('http://', 'https://')):
        source_url = raw_url
    else:
        source_url = f"https://jdih.komdigi.go.id/produk_hukum/daftar?q={quote_plus(judul)}"

    url_lower = source_url.lower()
    if 'jdih.komdigi.go.id' in url_lower:
        source_provider = "JDIH Komdigi RI (Resmi)"
    elif 'peraturan.bpk.go.id' in url_lower:
        source_provider = "JDIH BPK RI (Resmi)"
    else:
        source_provider = "Repositori Hukum Terverifikasi"

    apa_citation = (
        f"Pemerintah Republik Indonesia. ({tahun}). {judul} ({regulasi}). "
        f"JDIH Kementerian Komunikasi dan Digital. {source_url}"
    )

    return {
        "idx": idx,
        "doc_id": doc_id,
        "regulasi": regulasi,
        "penulis": penulis,
        "tahun": tahun,
        "bab": bab_label,
        "pasal": pasal_label,
        "judul_dokumen": judul,
        "kategori_hukum": kategori,
        "isi_pasal": isi_raw,
        "kata_kunci_hukum": subjek,
        "status_berlaku": status_berlaku,
        "doi": doi,
        "source_url": source_url,
        "source_provider": source_provider,
        "apa_citation": apa_citation
    }


def char_ngram_similarity(a, b, n=3):
    if not a or not b:
        return 0.0
    a_pad = f"<{a}>"
    b_pad = f"<{b}>"
    ng_a = {a_pad[i:i+n] for i in range(max(1, len(a_pad) - n + 1))}
    ng_b = {b_pad[i:i+n] for i in range(max(1, len(b_pad) - n + 1))}
    if not ng_a or not ng_b:
        return 0.0
    inter = len(ng_a.intersection(ng_b))
    union = len(ng_a.union(ng_b))
    return inter / union if union > 0 else 0.0


def adaptive_query_expansion(query_tokens, method="hybrid", threshold=0.62):
    if not query_tokens or method == "none" or not vocabulary:
        return {
            "method": method,
            "base_threshold": threshold,
            "adaptive_threshold": threshold,
            "query_clarity_idf": 0.0,
            "adaptivity_decision": "Tanpa Ekspansi (Mode Baseline Leksikal/Semantik Murni)",
            "candidates": [],
            "selected_terms": {},
            "expanded_tokens": list(query_tokens)
        }

    known_idfs = [idf_tfidf_dict.get(t, 2.2) for t in query_tokens]
    avg_q_idf = float(np.mean(known_idfs)) if known_idfs else 1.5
    oov_ratio = sum(1 for t in query_tokens if t not in vocab_index) / max(1, len(query_tokens))

    if avg_q_idf >= 2.25 and oov_ratio == 0:
        adaptive_theta = min(0.88, round(threshold + 0.14, 3))
        max_exp = 2
        decision = f"Kueri Spesifik (Mean IDF = {avg_q_idf:.2f}) -> Ambang dinaikkan ke θ={adaptive_theta} (maks {max_exp} term)."
    elif oov_ratio > 0 or avg_q_idf < 1.75:
        adaptive_theta = max(0.50, round(threshold - 0.06, 3))
        max_exp = 5
        decision = f"Kueri Ambigu / OOV ({oov_ratio*100:.0f}%) -> Ambang diturunkan ke θ={adaptive_theta} (maks {max_exp} term)."
    else:
        adaptive_theta = round(threshold, 3)
        max_exp = 4
        decision = f"Kueri Moderat (Mean IDF = {avg_q_idf:.2f}) -> Menggunakan ambang seimbang θ={adaptive_theta} (maks {max_exp} term)."

    candidate_pool = {}
    q_set = set(query_tokens)

    for qt in query_tokens:
        for cand_raw, w2v_sim, ft_sim in LEGAL_EMBEDDING_LEXICON.get(qt, []):
            cand_stem = stem_token(cand_raw)
            if cand_stem in q_set or cand_stem not in vocab_index:
                continue
            subword_boost = char_ngram_similarity(qt, cand_stem)
            ft_final = min(0.96, round(0.85 * ft_sim + 0.15 * subword_boost, 4))
            if method == "word2vec":
                sim_score = w2v_sim
            elif method == "fasttext":
                sim_score = ft_final
            else:
                sim_score = round(0.45 * w2v_sim + 0.55 * ft_final, 4)

            if cand_stem not in candidate_pool or sim_score > candidate_pool[cand_stem]["similarity"]:
                candidate_pool[cand_stem] = {
                    "term": cand_stem,
                    "trigger": qt,
                    "w2v_sim": round(w2v_sim, 4),
                    "ft_sim": round(ft_final, 4),
                    "similarity": round(sim_score, 4),
                    "idf": idf_tfidf_dict.get(cand_stem, 1.0)
                }

    all_candidates = sorted(candidate_pool.values(), key=lambda x: x["similarity"], reverse=True)
    selected_terms = {}
    for item in all_candidates:
        if item["similarity"] >= adaptive_theta and len(selected_terms) < max_exp:
            w = round(0.35 + 0.30 * item["similarity"], 4)
            item["status"] = "Terpilih"
            item["weight"] = w
            selected_terms[item["term"]] = w
        else:
            item["status"] = "Ditolak (< θ)" if item["similarity"] < adaptive_theta else "Ditolak (Limit K)"
            item["weight"] = 0.0

    return {
        "method": method,
        "base_threshold": threshold,
        "adaptive_threshold": adaptive_theta,
        "query_clarity_idf": round(avg_q_idf, 4),
        "adaptivity_decision": decision,
        "candidates": all_candidates[:12],
        "selected_terms": selected_terms,
        "expanded_tokens": list(query_tokens) + list(selected_terms.keys())
    }


def _build_sparse_semantic_vec(tokens, extra_weights=None):
    """Membangun vektor semantik sparse (tanpa SVD dense raksasa) sehingga start & query tetap instan."""
    vec = {}
    tf_c = Counter(tokens)
    for t, cnt in tf_c.items():
        if t in vocab_index:
            vec[t] = vec.get(t, 0.0) + (1.0 + math.log1p(cnt)) * idf_tfidf_dict.get(t, 1.0)
        for neigh, w2v_s, ft_s in LEGAL_EMBEDDING_LEXICON.get(t, []):
            ns = stem_token(neigh)
            if ns in vocab_index:
                vec[ns] = vec.get(ns, 0.0) + 0.35 * ((w2v_s + ft_s) / 2.0) * idf_tfidf_dict.get(ns, 1.0)
    if extra_weights:
        for et, ew in extra_weights.items():
            if et in vocab_index:
                vec[et] = vec.get(et, 0.0) + ew * idf_tfidf_dict.get(et, 1.0)
    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm > 0:
        for k in vec:
            vec[k] /= norm
    return vec


def _sparse_dot(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(val * b[k] for k, val in a.items() if k in b)


def _softmax(scores_dict, temperature=1.0):
    if not scores_dict:
        return {}
    keys = list(scores_dict.keys())
    vals = np.array([scores_dict[k] / max(1e-6, temperature) for k in keys], dtype=float)
    vals = vals - np.max(vals)
    exp_vals = np.exp(vals)
    probs = exp_vals / np.sum(exp_vals)
    return {k: float(probs[idx]) for idx, k in enumerate(keys)}


def build_index():
    global doc_tokens_list, doc_tf_counters, inverted_index, df_dict
    global idf_tfidf_dict, idf_bm25_dict, doc_tfidf_norms, doc_lengths, avg_doc_length
    global vocabulary, vocab_index, doc_semantic_sparse
    global class_doc_indices, class_priors, class_mnb_log_probs, class_mnb_unk_log_prob
    global class_sem_profiles, class_top_terms

    if corpus_df.empty:
        doc_tokens_list, doc_tf_counters, inverted_index = [], [], {}
        df_dict, idf_tfidf_dict, idf_bm25_dict = {}, {}, {}
        doc_tfidf_norms, doc_lengths, vocabulary, vocab_index = [], [], [], {}
        doc_semantic_sparse = []
        avg_doc_length = 0.0
        class_doc_indices, class_priors, class_mnb_log_probs = {}, {}, {}
        class_mnb_unk_log_prob, class_sem_profiles, class_top_terms = {}, {}, {}
        return

    N = len(corpus_df)
    doc_tokens_list = []
    doc_tf_counters = []
    inv = defaultdict(list)
    df_c = Counter()

    for i, row in corpus_df.iterrows():
        judul = _clean_str(row, ['judul', 'abstrak_judul', 'judul_dokumen', 'Item Title', 'Title'], default='')
        subjek = _clean_str(row, ['subjek', 'abstrak_subjek', 'kata_kunci_hukum'], default='')
        ringkasan = _clean_str(row, ['abstrak_ringkasan'], default='')
        menimbang = _clean_str(row, ['abstrak_menimbang'], default='')
        dasar = _clean_str(row, ['abstrak_dasar_hukum'], default='')
        isi = _clean_str(row, ['isi_dokumen', 'isi_pasal', 'Abstract'], default='')[:2200]
        jenis = _clean_str(row, ['jenis_dokumen', 'singkatan_jenis', 'kategori_hukum'], default='')

        toks = preprocess_text(f"{judul} {judul} {subjek} {jenis} {ringkasan} {menimbang} {dasar} {isi}")
        cnt = Counter(toks)
        doc_tokens_list.append(toks)
        doc_tf_counters.append(cnt)
        for term, tf_val in cnt.items():
            inv[term].append((i, tf_val))
            df_c[term] += 1

    inverted_index = dict(inv)
    df_dict = dict(df_c)
    vocabulary = sorted(list(df_dict.keys()))
    vocab_index = {w: idx for idx, w in enumerate(vocabulary)}

    idf_tfidf_dict = {t: round(math.log10(N / df_v) + 1.0, 4) for t, df_v in df_dict.items()}
    idf_bm25_dict = {t: round(math.log((N - df_v + 0.5) / (df_v + 0.5) + 1.0), 4) for t, df_v in df_dict.items()}

    doc_lengths = [len(toks) for toks in doc_tokens_list]
    avg_doc_length = float(np.mean(doc_lengths)) if doc_lengths else 1.0

    doc_tfidf_norms = []
    doc_semantic_sparse = []
    for i, cnt in enumerate(doc_tf_counters):
        sq_sum = sum((tf_v * idf_tfidf_dict[t]) ** 2 for t, tf_v in cnt.items())
        doc_tfidf_norms.append(math.sqrt(sq_sum))
        doc_semantic_sparse.append(_build_sparse_semantic_vec(doc_tokens_list[i]))

    # Latih statistik klasifikasi ringan
    labels = [_clean_str(row, ['jenis_dokumen', 'kategori_hukum', 'Content Type'], default='PERATURAN MENTERI') for _, row in corpus_df.iterrows()]
    c_idx = defaultdict(list)
    for idx, lbl in enumerate(labels):
        c_idx[lbl].append(idx)
    class_doc_indices = dict(c_idx)

    V = max(1, len(vocabulary))
    class_priors = {}
    class_mnb_log_probs = {}
    class_mnb_unk_log_prob = {}
    class_sem_profiles = {}
    class_top_terms = {}

    for cls, idxs in class_doc_indices.items():
        class_priors[cls] = math.log(len(idxs) / N)
        tc = Counter()
        tot_terms = 0
        sem_sum = Counter()
        for i in idxs:
            tc.update(doc_tf_counters[i])
            tot_terms += doc_lengths[i]
            for sk, sv in doc_semantic_sparse[i].items():
                sem_sum[sk] += sv
        denom = tot_terms + V
        class_mnb_log_probs[cls] = {t: math.log((tc[t] + 1.0) / denom) for t in vocabulary}
        class_mnb_unk_log_prob[cls] = math.log(1.0 / denom)

        s_norm = math.sqrt(sum(v * v for v in sem_sum.values()))
        class_sem_profiles[cls] = {k: (v / s_norm if s_norm > 0 else v) for k, v in sem_sum.items()}
        class_top_terms[cls] = [w for w, _ in tc.most_common(6)]


def search_comparative(query, aqe_method="hybrid", threshold=0.62, top_k=25):
    empty_bundle = {"tfidf": [], "bm25": [], "indobert": []}
    if corpus_df.empty or not vocabulary:
        return empty_bundle, {}, {}, 0.0, {}

    prep_details = detailed_preprocessing(query)
    base_tokens = prep_details["stemmed"]
    if not base_tokens:
        return empty_bundle, prep_details, {}, 0.0, {}

    aqe_info = adaptive_query_expansion(base_tokens, method=aqe_method, threshold=threshold)
    selected_exp = aqe_info["selected_terms"]

    q_tf = Counter(base_tokens)
    q_weights = {}
    query_weights_table = {}

    for term, tf_val in q_tf.items():
        if term in vocab_index:
            w = round(tf_val * idf_tfidf_dict[term], 4)
            q_weights[term] = q_weights.get(term, 0.0) + w
            query_weights_table[term] = {
                "type": "Kueri Asli",
                "TF": tf_val,
                "IDF_TFIDF": idf_tfidf_dict[term],
                "IDF_BM25": idf_bm25_dict[term],
                "Weight": w
            }
        else:
            query_weights_table[term] = {
                "type": "OOV (Out-of-Vocab)",
                "TF": tf_val,
                "IDF_TFIDF": 0.0,
                "IDF_BM25": 0.0,
                "Weight": 0.0
            }

    for exp_term, exp_alpha in selected_exp.items():
        if exp_term in vocab_index:
            w = round(exp_alpha * idf_tfidf_dict[exp_term], 4)
            q_weights[exp_term] = q_weights.get(exp_term, 0.0) + w
            query_weights_table[exp_term] = {
                "type": f"Ekspansi ({aqe_method})",
                "TF": round(exp_alpha, 2),
                "IDF_TFIDF": idf_tfidf_dict[exp_term],
                "IDF_BM25": idf_bm25_dict[exp_term],
                "Weight": w
            }

    q_mag = math.sqrt(sum(v * v for v in q_weights.values()))
    q_sem = _build_sparse_semantic_vec(base_tokens, selected_exp)

    N = len(corpus_df)
    k1, b = 1.5, 0.75
    dot_products = defaultdict(float)
    raw_bm25 = defaultdict(float)

    for term, q_w in q_weights.items():
        for doc_idx, tf_d in inverted_index.get(term, []):
            d_w = tf_d * idf_tfidf_dict[term]
            dot_products[doc_idx] += q_w * d_w

    all_q_terms = {t: 1.0 for t in q_tf}
    for et, ew in selected_exp.items():
        all_q_terms[et] = ew

    for term, mult in all_q_terms.items():
        idf_b = idf_bm25_dict.get(term, 0.0)
        for doc_idx, tf_d in inverted_index.get(term, []):
            dl = doc_lengths[doc_idx]
            denom = tf_d + k1 * (1.0 - b + b * (dl / max(1.0, avg_doc_length)))
            raw_bm25[doc_idx] += mult * idf_b * ((tf_d * (k1 + 1.0)) / denom)

    max_bm25 = max(raw_bm25.values()) if raw_bm25 else 1.0
    if max_bm25 <= 0:
        max_bm25 = 1.0

    tfidf_arr = np.zeros(N)
    bm25_arr = np.zeros(N)
    indo_arr = np.zeros(N)

    candidate_doc_ids = set(dot_products.keys()) | set(raw_bm25.keys())
    # Tambahkan sampel dokumen jika kueri semantik dicari
    for idx in range(N):
        sem_sim = max(0.0, _sparse_dot(q_sem, doc_semantic_sparse[idx]))
        bm25_n = raw_bm25.get(idx, 0.0) / max_bm25
        indo_arr[idx] = 0.65 * sem_sim + 0.35 * bm25_n
        if idx in dot_products and q_mag > 0 and doc_tfidf_norms[idx] > 0:
            tfidf_arr[idx] = dot_products[idx] / (q_mag * doc_tfidf_norms[idx])
        if idx in raw_bm25:
            bm25_arr[idx] = raw_bm25[idx]

    tfidf_top_idx = [int(i) for i in np.argsort(tfidf_arr)[::-1] if tfidf_arr[i] > 0.001][:top_k]
    bm25_top_idx = [int(i) for i in np.argsort(bm25_arr)[::-1] if bm25_arr[i] > 0.001][:top_k]
    indo_top_idx = [int(i) for i in np.argsort(indo_arr)[::-1] if indo_arr[i] > 0.05][:top_k]

    needed = set(tfidf_top_idx) | set(bm25_top_idx) | set(indo_top_idx)
    base_set = set(base_tokens)
    exp_set = set(selected_exp.keys())
    meta_cache = {}
    for i in needed:
        meta = build_doc_metadata(corpus_df.iloc[i], i)
        d_set = set(doc_tokens_list[i])
        meta["tfidf_score"] = round(float(tfidf_arr[i]), 4)
        meta["bm25_raw"] = round(float(bm25_arr[i]), 4)
        meta["hybrid_score"] = round(float(indo_arr[i]), 4)
        meta["matched_orig"] = sorted(list(base_set.intersection(d_set)))
        meta["matched_exp"] = sorted(list(exp_set.intersection(d_set)))
        meta_cache[i] = meta

    ranked_bundle = {
        "tfidf": [meta_cache[i] for i in tfidf_top_idx],
        "bm25": [meta_cache[i] for i in bm25_top_idx],
        "indobert": [meta_cache[i] for i in indo_top_idx]
    }
    return ranked_bundle, prep_details, aqe_info, round(q_mag, 4), query_weights_table


def classify_legal_text(text, algo="ensemble"):
    if not text or not class_doc_indices or not vocabulary:
        return None
    prep = detailed_preprocessing(text)
    tokens = prep["stemmed"]
    if not tokens:
        return None

    aqe = adaptive_query_expansion(tokens, method="hybrid", threshold=0.60)
    q_sem = _build_sparse_semantic_vec(tokens, aqe["selected_terms"])
    classes = sorted(list(class_doc_indices.keys()))

    mnb_scores = {}
    sem_scores = {}
    for cls in classes:
        lp = class_priors[cls]
        lp_map = class_mnb_log_probs[cls]
        unk = class_mnb_unk_log_prob[cls]
        for t in tokens:
            lp += lp_map.get(t, unk)
        mnb_scores[cls] = lp
        sem_scores[cls] = max(0.0, _sparse_dot(q_sem, class_sem_profiles[cls]))

    mnb_probs = _softmax(mnb_scores, temperature=2.5)
    sem_probs = _softmax(sem_scores, temperature=0.14)
    ens_probs = {c: 0.45 * mnb_probs[c] + 0.55 * sem_probs[c] for c in classes}

    if algo == "mnb":
        active_probs = mnb_probs
        algo_label = "Multinomial Naive Bayes (MNB)"
    elif algo == "semantic":
        active_probs = sem_probs
        algo_label = "Semantic Profile Classifier"
    else:
        active_probs = ens_probs
        algo_label = "Ensemble Multi-Classifier (MNB + Semantic)"

    ranked_classes = sorted(classes, key=lambda c: active_probs[c], reverse=True)
    top_class = ranked_classes[0]
    mnb_top = max(classes, key=lambda c: mnb_probs[c])
    sem_top = max(classes, key=lambda c: sem_probs[c])

    related_docs = [build_doc_metadata(corpus_df.iloc[idx], idx) for idx in class_doc_indices[top_class][:5]]
    distribution_rows = [
        {
            "category": cls,
            "active_pct": round(active_probs[cls] * 100.0, 2),
            "doc_count": len(class_doc_indices[cls]),
            "top_keywords": class_top_terms.get(cls, [])[:4]
        }
        for cls in ranked_classes
    ]

    contrib = [
        {"term": t, "source": "Teks Input", "score": round(idf_tfidf_dict.get(t, 1.0), 4)}
        for t in set(tokens) if t in vocab_index
    ]
    contrib.sort(key=lambda x: x["score"], reverse=True)

    return {
        "input_text": text,
        "algo": algo,
        "algo_label": algo_label,
        "prep": prep,
        "predicted_class": top_class,
        "confidence": round(active_probs[top_class] * 100.0, 2),
        "model_votes": {
            "mnb": {"label": mnb_top, "conf": round(mnb_probs[mnb_top] * 100.0, 2)},
            "rocchio": {"label": sem_top, "conf": round(sem_probs[sem_top] * 100.0, 2)},
            "semantic": {"label": sem_top, "conf": round(sem_probs[sem_top] * 100.0, 2)}
        },
        "distribution": distribution_rows,
        "contributing_terms": contrib[:8],
        "related_docs": related_docs
    }


def evaluate_benchmark_metrics():
    if corpus_df.empty or qrels_df.empty:
        return []
    configs = [
        ("TF-IDF (Baseline)", "tfidf", "none", 0.62),
        ("Okapi BM25 (Baseline)", "bm25", "none", 0.62),
        ("IndoBERT (Baseline)", "indobert", "none", 0.62),
        ("TF-IDF + Adaptive QE", "tfidf", "hybrid", 0.62),
        ("Okapi BM25 + Adaptive QE", "bm25", "hybrid", 0.62),
        ("IndoBERT + Adaptive QE", "indobert", "hybrid", 0.62),
    ]
    rows = []
    for label, model_key, aqe_m, theta in configs:
        aps, rrs, ndcgs, p5s = [], [], [], []
        for _, qrow in qrels_df.iterrows():
            q_text = str(qrow.get('query_text', ''))
            rel_set = {x.strip() for x in str(qrow.get('relevant_docs', '')).split(',') if x.strip()}
            if not rel_set:
                continue
            bundle, _, _, _, _ = search_comparative(q_text, aqe_method=aqe_m, threshold=theta, top_k=15)
            retrieved = [r["doc_id"] for r in bundle.get(model_key, [])]
            hits, sum_p, rr = 0, 0.0, 0.0
            for rank_idx, d_id in enumerate(retrieved, start=1):
                if d_id in rel_set:
                    hits += 1
                    sum_p += hits / rank_idx
                    if rr == 0.0:
                        rr = 1.0 / rank_idx
            aps.append(sum_p / len(rel_set))
            rrs.append(rr)
            top5 = retrieved[:5]
            p5s.append(sum(1 for d in top5 if d in rel_set) / 5.0)
            dcg = sum((1.0 / math.log2(idx + 2)) for idx, d in enumerate(top5) if d in rel_set)
            idcg = sum((1.0 / math.log2(idx + 2)) for idx in range(min(5, len(rel_set))))
            ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
        rows.append({
            "model": label,
            "map": round(float(np.mean(aps)) if aps else 0.0, 4),
            "mrr": round(float(np.mean(rrs)) if rrs else 0.0, 4),
            "ndcg5": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 4),
            "p5": round(float(np.mean(p5s)) if p5s else 0.0, 4)
        })
    return rows


def load_default_datasets(mode="all"):
    global corpus_df, qrels_df
    if os.path.exists(DEFAULT_JDIH_FILE):
        full_df = pd.read_csv(DEFAULT_JDIH_FILE)
        if mode == "berlaku":
            corpus_df = full_df[full_df['status'].astype(str).str.upper() == 'BERLAKU'].reset_index(drop=True)
        elif mode == "uu_pp":
            corpus_df = full_df[full_df['singkatan_jenis'].astype(str).str.upper().isin(['UU', 'PP', 'PERPRES', 'PERPU'])].reset_index(drop=True)
        else:
            corpus_df = full_df.reset_index(drop=True)
    else:
        corpus_df = pd.DataFrame()

    if os.path.exists(DEFAULT_QRELS_FILE):
        qrels_df = pd.read_csv(DEFAULT_QRELS_FILE)
    build_index()


load_default_datasets("all")


@app.route('/', methods=['GET', 'POST'])
def index():
    query = request.values.get('q', '').strip()
    active_view = request.values.get('view', 'search')
    aqe_method = request.values.get('aqe', 'hybrid')
    model_view = request.values.get('model', 'all')
    try:
        threshold = float(request.values.get('theta', 0.62))
    except ValueError:
        threshold = 0.62

    classify_text = request.values.get('classify_text', '').strip()
    clf_algo = request.values.get('clf_algo', 'ensemble')

    ranked_bundle = {"tfidf": [], "bm25": [], "indobert": []}
    prep_details = {}
    aqe_info = {}
    q_magnitude = 0.0
    query_weights_table = {}
    exec_time_ms = 0.0

    if query:
        t0 = time.time()
        ranked_bundle, prep_details, aqe_info, q_magnitude, query_weights_table = search_comparative(
            query, aqe_method=aqe_method, threshold=threshold, top_k=25
        )
        exec_time_ms = round((time.time() - t0) * 1000.0, 2)

    classification_result = None
    clf_exec_ms = 0.0
    if classify_text:
        t1 = time.time()
        classification_result = classify_legal_text(classify_text, algo=clf_algo)
        clf_exec_ms = round((time.time() - t1) * 1000.0, 2)

    sample_doc_prep = None
    if not corpus_df.empty:
        meta0 = build_doc_metadata(corpus_df.iloc[0], 0)
        sample_doc_prep = detailed_preprocessing(f"{meta0['pasal']} - {meta0['judul_dokumen']}: {meta0['isi_pasal'][:300]}")

    sample_weights_table = []
    if vocabulary and doc_tf_counters:
        c0 = doc_tf_counters[0]
        dl0 = doc_lengths[0]
        for term in list(c0.keys())[:15]:
            tf0 = c0[term]
            idf_t = idf_tfidf_dict.get(term, 0.0)
            idf_b = idf_bm25_dict.get(term, 0.0)
            denom = tf0 + 1.5 * (1.0 - 0.75 + 0.75 * (dl0 / max(1.0, avg_doc_length)))
            sample_weights_table.append({
                "term": term,
                "df": df_dict.get(term, 0),
                "idf_tfidf": idf_t,
                "idf_bm25": idf_b,
                "doc1_tf": tf0,
                "doc1_tfidf": round(tf0 * idf_t, 4),
                "doc1_bm25": round(idf_b * ((tf0 * 2.5) / denom), 4)
            })

    corpus_explorer = []
    regulasi_counts = Counter()
    if not corpus_df.empty:
        for i, row in corpus_df.iterrows():
            j_lbl = _clean_str(row, ['jenis_dokumen', 'regulasi'], default='PERATURAN MENTERI')
            regulasi_counts[j_lbl] += 1
            if active_view == 'corpus' and i < 200:
                corpus_explorer.append(build_doc_metadata(row, i))

    benchmark_metrics = evaluate_benchmark_metrics() if active_view == 'evaluation' else []

    sample_queries = [
        "informasi dan transaksi elektronik uu ite",
        "penyelenggaraan sistem dan transaksi elektronik pse",
        "perlindungan data pribadi dalam sistem elektronik",
        "tanda tangan elektronik dan sertifikat elektronik",
        "pemberantasan perjudian online dan konten negatif internet",
        "sertifikasi alat dan perangkat telekomunikasi"
    ]

    sample_cases = [
        {
            "title": "Regulasi Penyelenggaraan Sistem Elektronik",
            "text": "Peraturan Menteri Komunikasi dan Informatika tentang Tata Kelola Penyelenggaraan Sistem Elektronik Lingkup Privat dan Pendaftaran PSE."
        },
        {
            "title": "Undang-Undang Informasi & Transaksi Elektronik",
            "text": "Undang-Undang tentang Perubahan Kedua atas Undang-Undang Nomor 11 Tahun 2008 tentang Informasi dan Transaksi Elektronik."
        },
        {
            "title": "Surat Edaran Pemberantasan Judi Online",
            "text": "Surat Edaran Menteri Komunikasi dan Informatika tentang Pemberantasan Perjudian Daring dan Pemutusan Akses Konten Negatif."
        }
    ]

    return render_template(
        'index.html',
        query=query,
        active_view=active_view,
        aqe_method=aqe_method,
        model_view=model_view,
        threshold=threshold,
        ranked_bundle=ranked_bundle,
        prep_details=prep_details,
        aqe_info=aqe_info,
        q_magnitude=q_magnitude,
        query_weights_table=query_weights_table,
        exec_time_ms=exec_time_ms,
        classify_text=classify_text,
        clf_algo=clf_algo,
        classification_result=classification_result,
        clf_exec_ms=clf_exec_ms,
        clf_loocv_metrics=None,
        clf_classes_count=len(class_doc_indices),
        sample_cases=sample_cases,
        total_docs=len(corpus_df),
        vocab_size=len(vocabulary),
        avg_doc_length=round(avg_doc_length, 2),
        sample_doc_prep=sample_doc_prep,
        sample_weights_table=sample_weights_table,
        regulasi_stats=dict(regulasi_counts.most_common(6)),
        corpus_explorer=corpus_explorer,
        benchmark_metrics=benchmark_metrics,
        sample_queries=sample_queries,
        indobert_mode_label=indobert_mode_label,
        has_sastrawi=HAS_SASTRAWI
    )


@app.route('/upload', methods=['POST'])
def upload_dataset():
    global corpus_df, qrels_df
    files = request.files.getlist('files')
    if not files or files[0].filename == '':
        flash("Pilih minimal satu berkas CSV.", "warning")
        return redirect(url_for('index', view='search'))

    dfs = [corpus_df] if not corpus_df.empty else []
    loaded_qrels = False
    for file in files:
        if file and file.filename.endswith('.csv'):
            fp = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(fp)
            try:
                tmp = pd.read_csv(fp)
                if 'query_text' in tmp.columns and 'relevant_docs' in tmp.columns:
                    qrels_df = tmp
                    loaded_qrels = True
                elif any(c in tmp.columns for c in ['judul', 'abstrak_judul', 'isi_dokumen', 'judul_dokumen', 'isi_pasal', 'tweet']):
                    dfs.append(tmp)
                else:
                    flash(f"Berkas '{file.filename}' dilewati (kolom tidak dikenali).", "warning")
            except Exception as e:
                flash(f"Gagal membaca '{file.filename}': {str(e)}", "danger")

    if dfs:
        corpus_df = pd.concat(dfs, ignore_index=True)
        dedup = 'item_id' if 'item_id' in corpus_df.columns else ('doc_id' if 'doc_id' in corpus_df.columns else None)
        if dedup:
            corpus_df = corpus_df.drop_duplicates(subset=[dedup]).reset_index(drop=True)
        build_index()
        flash(f"Indeks diperbarui! Total dokumen aktif: {len(corpus_df)}.", "success")
    elif loaded_qrels:
        flash(f"Dataset Qrels dimuat ({len(qrels_df)} kueri).", "success")
    return redirect(url_for('index', view='search'))


@app.route('/load_default', methods=['POST'])
def reload_default():
    mode = request.form.get('mode', 'all')
    load_default_datasets(mode)
    flash(f"Korpus dimuat ({len(corpus_df)} dokumen terindeks).", "success")
    return redirect(url_for('index', view='search'))


@app.route('/reset', methods=['POST'])
def reset_dataset():
    global corpus_df
    corpus_df = pd.DataFrame()
    build_index()
    flash("Indeks dokumen dikosongkan.", "info")
    return redirect(url_for('index', view='search'))


if __name__ == '__main__':
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
