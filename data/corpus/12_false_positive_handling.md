<!-- SYNTHETIC / FICTIONAL SOP — generated for an NLP/RAG demo. "Acme Pay", all entities, thresholds, and rules are invented and self-consistent within this corpus only. NOT real policy, NOT legal/compliance advice, NOT based on any real company. -->

# Acme Pay — AML Operations Manual
## Document 12: False Positive Handling & Feedback Loop

### 1. Definition
A false positive is an alert that, after investigation, shows no suspicious activity and has a documented legitimate explanation.

### 2. Disposing a false positive
1. Document the **specific** legitimate explanation (not just "looks fine").
2. Reference the supporting evidence.
3. Tag the case with a standard false-positive reason code.
4. Close the case with disposition **False Positive**.

### 3. Reason codes (examples)
- FP-01: Verified legitimate merchant settlement.
- FP-02: Known salary / payroll pattern.
- FP-03: Family transfer with consistent history.
- FP-04: Sanctions name-match cleared (different individual).
- FP-05: Data/system artefact (duplicate or mis-booked transaction).

### 4. Feedback loop to rule tuning
False-positive reason codes are aggregated **monthly** and reviewed with the rule-tuning function. Rules with persistently high false-positive rates are recalibrated to reduce analyst burden without lowering true-positive capture. This is the team's primary efficiency mechanism.

### 5. Caution
A false-positive disposition must never be used to clear an alert quickly without genuine investigation. Inadequately justified false positives are flagged in quality review.
