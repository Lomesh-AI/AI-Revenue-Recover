# Phase 3: Explicit Denominator Specification for Channel Allocation Tables

## 1. Mathematical Definitions of Metrics in the Channel Allocation Table

### Definition A: Action Share Among Dispatched Decisions in Bucket
$$\text{Action Share (\%)} = \frac{\text{Channel Actions Dispatched in Bucket}}{\text{Total Action Decisions Dispatched in Bucket}} \times 100\%$$
- **Denominator:** Total Action Decisions Dispatched in that specific amount bucket across the 120-hour simulation lifecycle.
- **Values for Oracle:**
  - Low Bucket (< ₹1,500): 665.8 emails / 2,485.0 total actions = **26.8% Action Share** | 544.0 links / 2,485.0 = **21.9% Action Share**
  - Mid Bucket (₹1,500 - ₹5,000): 256.3 emails / 961.4 total actions = **26.7% Action Share** | 210.1 links / 961.4 = **21.8% Action Share**
  - High Bucket (> ₹5,000): 110.6 emails / 412.1 total actions = **26.8% Action Share** | 83.7 links / 412.1 = **20.3% Action Share**

### Definition B: Mean Touches Per Case in Bucket
$$\text{Mean Touches Per Case} = \frac{\text{Channel Actions Dispatched in Bucket}}{\text{Total Unique Accounts in Bucket}}$$
- **Denominator:** Total Unique Accounts / Cases belonging to that amount tier in a 1,000-case cohort.
- **Values for Oracle:**
  - Low Bucket (< ₹1,500, 649.2 cases): **1.03 emails / case** | **0.84 links / case**
  - Mid Bucket (₹1,500 - ₹5,000, 247.4 cases): **1.04 emails / case** | **0.85 links / case**
  - High Bucket (> ₹5,000, 103.3 cases): **1.07 emails / case** | **0.81 links / case**

### Definition C: Share of Global Channel Volume
$$\text{Share of Global Volume (\%)} = \frac{\text{Channel Actions Dispatched in Bucket}}{\text{Total Global Channel Actions Dispatched Across All Buckets}} \times 100\%$$
- **Denominator:** Total lifecycle channel actions across all buckets (1,032.7 emails total, 837.8 links total).
- **Values for Oracle:**
  - Low Bucket: **64.5% of all emails (665.8 / 1032.7)** | **64.9% of all links (544.0 / 837.8)**
  - Mid Bucket: **24.8% of all emails (256.3 / 1032.7)** | **25.1% of all links (210.1 / 837.8)**
  - High Bucket: **10.7% of all emails (110.6 / 1032.7)** | **10.0% of all links (83.7 / 837.8)**
