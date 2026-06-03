<!-- SYNTHETIC / FICTIONAL SOP — generated for an NLP/RAG demo. "Acme Pay", all entities, thresholds, and rules are invented and self-consistent within this corpus only. NOT real policy, NOT legal/compliance advice, NOT based on any real company. -->

# Acme Pay — AML Operations Manual
## Document 02: KYC & Customer Onboarding Procedure

### 1. KYC tiers
Acme Pay operates a tiered KYC model.

| Tier | Requirements | Wallet balance limit | Monthly transaction limit |
|------|--------------|----------------------|---------------------------|
| Tier 0 (Minimum KYC) | Mobile number + OTP verification | ₹10,000 | ₹20,000 |
| Tier 1 (Full KYC) | Government photo ID + address proof + liveness selfie | ₹2,00,000 | ₹10,00,000 |
| Tier 2 (Merchant) | Tier 1 + business registration + beneficial-owner declaration | As contracted | As contracted |

### 2. Customer Due Diligence (CDD) at onboarding
At onboarding every customer is:
1. Identity-verified against the submitted government ID.
2. Screened against sanctions and PEP lists (see Document 10).
3. Risk-rated as **Low**, **Medium**, or **High** using the onboarding risk model.

### 3. Risk rating inputs
- Geography of the customer and expected counterparties.
- Product type (wallet vs merchant).
- Expected transaction volume and value.
- PEP status and adverse-media hits.

### 4. Re-KYC (periodic refresh)
- **Standard-risk customers:** Re-KYC every **24 months**.
- **High-risk customers:** Re-KYC every **12 months**.
- Re-KYC is also triggered immediately on a material change (e.g., a new PEP match, a sanctions near-match, or a Severity-1 alert).

### 5. Handling missing or refused information
If a customer refuses to provide required KYC information, or provides information that appears intentionally misleading, the analyst must:
1. Decline to upgrade or onboard the account.
2. Place the account in **Restricted** status (inbound only, no withdrawals).
3. Notify the MLRO, who decides whether the circumstances warrant an STR.
