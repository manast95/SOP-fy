<!-- SYNTHETIC / FICTIONAL SOP — generated for an NLP/RAG demo. "Acme Pay", all entities, thresholds, and rules are invented and self-consistent within this corpus only. NOT real policy, NOT legal/compliance advice, NOT based on any real company. -->

# Acme Pay — AML Operations Manual
## Document 04: Structuring Detection SOP

### 1. Definition
Structuring (also "smurfing") is deliberately breaking a large sum into multiple smaller transactions to stay below reporting or detection thresholds.

### 2. Detection trigger
Rule **TM-03** fires when there are **3 or more** transactions, each valued between **₹8,00,000 and ₹9,99,999** (i.e., just under the ₹10,00,000 high-value threshold), to or from the same counterparty cluster within a rolling **48 hours**. The fired alert is **Sev-2 (High)**.

### 3. Investigation steps
1. Confirm the transactions belong to a single counterparty cluster (shared device, IP, bank account, or beneficiary).
2. Aggregate the total value across the 48-hour window.
3. Check whether the aggregate would have crossed the CTR threshold (Document 08) had it been a single transaction.
4. Review the customer's KYC tier, risk rating, and prior alert history.
5. Assess whether there is a legitimate business explanation (e.g., genuine merchant settlements).

### 4. Disposition
- If a plausible legitimate explanation exists and is documented: dispose as **False Positive** with full rationale (Document 12).
- If structuring is suspected: escalate per the **Sev-2** path (Document 06) and prepare an STR recommendation (Document 07).

### 5. Note
Structuring suspicion does **not** require the aggregate to exceed any monetary threshold. The intent to evade detection is itself the suspicious indicator.
