# TicketSense-AI Data Directory

This directory holds the datasets, sample batch inputs, and runtime human-correction logs for **TicketSense-AI**.

---

## 1. Directory Structure

- `raw/` *(git-ignored)*: Original upstream datasets inspected during data curation (`devtry3d/support-ticket-classification`, plus excluded corpora `Banking77`, `Bitext`, `CLINC150`, `irongateprd`, `SupportTickets-Mini`).
- `processed/` *(git-ignored for public Git compliance; included in supervisor submission archive)*: Curated splits (`ticketsense_dataset.csv`, `ticketsense_test.csv`, `ticketsense_synthetic_expansion_v1.csv`, `dataset_review_required.csv`) and the full data specification (`data/processed/README.md`).
- `corrections/` *(git-ignored)*: Append-only manual overrides logged by reviewers in the Streamlit UI (`runtime_corrections.csv`).
- `sample_tickets.csv` *(tracked)*: A clean, 100% synthetic 15-ticket CSV spanning all 5 operational categories for immediate batch testing on a fresh clone.

---

## 2. Dataset Provenance & Licensing

| Source | Rows | Split Allocation | Provenance & License Notes |
| :--- | :---: | :--- | :--- |
| **`devtry3d/support-ticket-classification`** (Kaggle) | 400 | 320 Train, 80 Validation | Public Kaggle dataset tagged MIT on Kaggle across 4 categories (`account_access`, `billing`/`refund_request`, `shipping_delivery`, `bug_report`). Because original upstream ownership and redistribution rights are unverified, processed CSVs containing `devtry3d` text are restricted to private academic research within Infinitiv AI and are withheld from public GitHub tracking (see `data/processed/README.md` Section 11). |
| **AI-Drafted Synthetic Corpus** | 200 | 80 Train (`General Inquiry`), 20 Validation (`General Inquiry`), 100 Locked Test (20 per class) | Synthetically generated to supply the missing `General Inquiry` category and an independent 100-ticket test partition. |
| **Synthetic Expansion v1** (`ticketsense_synthetic_expansion_v1.csv`) | 200 | 200 Train (40 per category) | Targeted synthetic expansion generated to cover missing support vocabulary (2FA/MFA, SAML, magic links, HTTP 429, VAT, customs holds). |

**Total Corpus:** **800 labelled tickets** — **600 Train** (400 `devtry3d` + 200 synthetic expansion), **100 Validation**, and **100 Locked Test**.

---

## 3. Synthetic Data Methodology & Leakage Prevention

- **Deduplication & Similarity Checks:** Exact duplicates are removed; near-duplicates in the synthetic expansion were checked against train, validation, and test splits (maximum cosine similarity `0.74 < 0.85` threshold; zero cross-split group overlap).
- **Group-Aware Splitting:** Paraphrased variants share a `group_id`, with 0 groups crossing train/validation/test boundaries.
- **Subject Removal:** Email subject lines were stripped to prevent trivial keyword leakage.

---

## 4. Label Definitions

### Categories (5 Classes)
1. **Billing:** Invoices, duplicate/unauthorized charges, refunds, recurring subscriptions, payment declines.
2. **Technical Issue:** Application crashes, HTTP 429/500 errors, UI bugs, synchronization or export failures.
3. **Account Access:** Login lockouts, password resets, 2FA/MFA codes, SSO/SAML failures, session expiry.
4. **Delivery:** Delayed or missing shipments, courier tracking, damaged parcels, customs holds, address updates.
5. **General Inquiry:** Product capabilities, pricing quotes, compatibility, store/support hours, general policies.

### Priority Rubric (3 Classes via Impact × Urgency)
Priority is derived deterministically from **Impact (`I1` Minor, `I2` Moderate, `I3` Severe)** and **Urgency (`U1` Standard, `U2` Elevated, `U3` Critical)**:
- **High:** `(I2, U3)`, `(I3, U2)`, `(I3, U3)`
- **Medium:** `(I1, U3)`, `(I2, U2)`, `(I3, U1)`
- **Low:** `(I1, U1)`, `(I1, U2)`, `(I2, U1)`

---

## 5. PII Handling & Privacy

- Automated regex scans for email addresses, phone numbers, payment card numbers, SSNs, and URLs were executed across the 600 core records.
- One raw record (`TS-0407`) containing email addresses was redacted to `(email removed)`.
- Remaining records have 0 regex matches; however, regex scanning does not exhaustively detect free-text personal names.

---

## 6. Reproducibility Instructions

1. **Supervisor Submission Archive:** The processed splits (`data/processed/*.csv`) and pre-trained models (`models/*.joblib`) are bundled directly in `TicketSense-AI_Final_Submission.zip`.
2. **Fresh Public Git Clone:**
   - The two trained `.joblib` models are tracked in `models/` so `streamlit run app.py` and `pytest` work immediately.
   - Use `data/sample_tickets.csv` to test batch CSV inference in the UI.
   - To retrain from scratch, obtain `devtry3d/support-ticket-classification` from Kaggle, place the processed splits under `data/processed/`, verify SHA-256 checksums, and run training:
     ```powershell
     .venv\Scripts\python.exe scripts/verify_integrity.py
     .venv\Scripts\python.exe scripts/train.py
     .venv\Scripts\python.exe scripts/train_priority.py
     ```
