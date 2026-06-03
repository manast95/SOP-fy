<!-- SYNTHETIC / FICTIONAL SOP — generated for an NLP/RAG demo. "Acme Pay", all entities, thresholds, and rules are invented and self-consistent within this corpus only. NOT real policy, NOT legal/compliance advice, NOT based on any real company. -->

# Acme Pay — AML Operations Manual
## Document 14: Analyst Training Module

### 1. Onboarding training
New AML analysts complete a **2-week** structured onboarding covering KYC tiers, the transaction-monitoring rules (Document 03), triage and SLAs (Document 05), escalation (Document 06), and case documentation (Document 11). Onboarding ends with a competency assessment; a pass mark of **80%** is required before working live alerts.

### 2. Ongoing training
- **Annual refresher** on the full AML programme, mandatory for all analysts.
- **Quarterly typology updates** covering newly observed laundering methods.
- **Ad-hoc bulletins** when a new rule or list is deployed.

### 3. Worked example: structuring
*Scenario:* A customer sends four transfers of ₹9,50,000 each to the same beneficiary within 36 hours.
*Correct handling:* Rule TM-03 fires (3+ transactions of ₹8,00,000–₹9,99,999 within 48 hours), severity Sev-2. The analyst aggregates the value, checks for a legitimate explanation, and — absent one — prepares an STR recommendation and escalates on the Sev-2 path.

### 4. Worked example: rapid pass-through
*Scenario:* ₹20,00,000 arrives and ₹19,00,000 leaves within 40 minutes, repeated three times in a day.
*Correct handling:* Rule TM-02 fires (≥90% out within 60 minutes, 3+ events in 24h), severity Sev-2. Investigate the source and destination; this is a classic funnelling pattern.

### 5. Competency expectations
Analysts are expected to triage within SLA, write clear narratives, apply the correct severity, and never tip off a customer.
