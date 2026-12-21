# Technical Assessment Report: Migration of CI Infrastructure from Cloud-Hosted to Self-Hosted Runners

**To:** CTO and Management Team
**From:** Lead Engineering Platform
**Date:** October 26, 2023
**Subject:** Feasibility and Strategic Analysis of Moving CI/CD Infrastructure to Self-Hosted Runners

## 1. Executive Summary

This report evaluates the strategic viability of migrating the company’s Continuous Integration (CI) infrastructure from cloud-hosted runners (managed by the CI provider) to self-hosted runners (operated on internal infrastructure). The primary drivers for this analysis are cost optimization, operational control, and strict compliance with EU data residency requirements.

Our analysis indicates that migrating to self-hosted runners is strategically advantageous and financially beneficial, provided we adopt a hybrid model that addresses the constraints of our current staffing capacity. With a monthly CI bill of $6,400 and 180,000 monthly minutes consumed, the cost-per-minute is significantly higher than the market rate for raw compute resources. By shifting to self-hosted infrastructure, we project a potential 40–60% reduction in infrastructure costs while gaining granular control over build environments.

However, the primary risk is the operational burden on our single Platform Engineer. To mitigate this, we recommend a phased migration using a hybrid approach, keeping lightweight, low-risk pipelines on cloud runners while moving heavy, data-sensitive, and high-volume builds to a dedicated, containerized self-hosted cluster. This report details the current state, financial implications, security benefits, and a detailed 12-week migration plan.

## 2. Current Situation Analysis

### 2.1 Operational Context
The company operates with a team of 40 engineers. The engineering workflow is heavily dependent on a cloud-based CI/CD provider (e.g., GitHub Actions, GitLab CI, or CircleCI) for building, testing, and deploying software. The current infrastructure relies exclusively on cloud-hosted runners, which are ephemeral virtual machines provided and managed by the vendor.

### 2.2 Workload Metrics
*   **Volume:** Approximately 9,000 CI minutes per working day. Assuming 21 working days per month, this totals **189,000 minutes per month**.
*   **Duration:** Individual builds range from 12 to 25 minutes, indicating complex test suites, large dependency trees, or intensive compilation tasks.
*   **Peak Load:** Build durations suggest that parallelism is critical to developer velocity. Developers are likely experiencing queue times if concurrency limits are reached during peak hours.

### 2.3 Infrastructure and Personnel
*   **Platform Capacity:** The company employs **one dedicated Platform Engineer**. This is a critical constraint. Any infrastructure change that significantly increases maintenance overhead poses a high risk to operational stability.
*   **Security Posture:** The company handles sensitive data and is bound by a strict policy requiring all secrets and proprietary code to remain within the European Union (EU).

### 2.4 The Problem with Cloud-Hosted Runners
While cloud-hosted runners offer simplicity and near-zero maintenance, they present three distinct challenges for our organization:
1.  **Cost Inefficiency:** At $6,400/month for ~189,000 minutes, the effective cost is roughly **$0.034 per minute** (excluding storage and API call surcharges). Public cloud spot instances for general-purpose compute often cost 1/3 to 1/2 of this rate.
2.  **Data Residency Ambiguity:** While providers claim EU compliance, relying on third-party multi-tenant infrastructure introduces complexity in proving strict data isolation to auditors. The risk of data leakage via runner memory (due to imperfect ephemeral teardown) is non-zero.
3.  **Lack of Control:** We cannot customize the underlying OS, pre-install specific system-level dependencies, or utilize hardware accelerators (GPU) cost-effectively.

## 3. Financial Analysis: The Cost of Ownership

The decision to self-host is primarily a trade-off between *Direct Compute Cost* and *Operational Labor Cost*.

### 3.1 Current Cost Structure
*   **Monthly CI Bill:** $6,400
*   **Annual CI Spend:** $76,800
*   **Hidden Costs:** Overages during release weeks, storage fees for cached dependencies, and paid add-ons for concurrency scaling.

### 3.2 Projected Self-Hosted Cost Structure
To estimate savings, we model a self-hosted cluster capable of handling 9,000 minutes/day.

**Assumptions:**
*   **Concurrency Need:** To keep builds within 20 minutes, we assume we need approximately 30–40 concurrent runners during peak hours, averaging 15–20 active runners.
*   **Infrastructure Provider:** Using a spot/pre-emptible instance strategy on an EU-compliant cloud provider (e.g., AWS eu-central-1, Hetzner, or OVHcloud).
*   **Hardware:** General Purpose instances (e.g., 8 vCPUs, 16GB RAM) suffice for most builds.

**Cost Model:**
*   **Compute:** 15 concurrent instances * 24/7 availability * 21 working days = 7,560 instance-hours.
    *   At a conservative blended rate of $0.10/hour (spot + on-demand mix), compute cost is **$756/month**.
*   **Storage & Networking:** Logs, artifact storage (S3/Blob), and egress. Estimated at **$200/month**.
*   **Monitoring/Logging Infrastructure:** Lightweight stack (Prometheus/Grafana) running on the same cluster. **$0 incremental cost** if consolidated.

**Subtotal (Infrastructure):** ~$950 – $1,200 per month.

### 3.3 The Labor Cost Factor
Self-hosting introduces maintenance. The Platform Engineer must patch OSs, manage security updates, troubleshoot hung runners, and manage scaling logic.

*   **Estimate:** 10–15 hours per month of dedicated time.
*   **Opportunity Cost:** If the Platform Engineer’s fully loaded cost is $100/hour, 15 hours adds **$1,500/month** in labor cost.

### 3.4 Net Financial Impact
*   **Cloud-Hosted Total:** $6,400/month.
*   **Self-Hosted Total:** $1,200 (Infra) + $1,500 (Labor) = **$2,700/month**.
*   **Projected Savings:** **$3,700/month** ($44,400/year).

*Note: Even if the labor burden doubles (20 hours/month), the savings remain significant. However, if labor exceeds 40 hours/month, the economic advantage diminishes, pushing the decision toward purely operational/security grounds.*

## 4. Security and Compliance Implications

### 4.1 EU Data Residency
Cloud-hosted runners are shared, multi-tenant environments. Although major providers offer EU regions, the exact location of the *runner* executing a specific build can sometimes be ambiguous or subject to sub-processor routing.
*   **Self-Hosted Advantage:** By running runners on VMs explicitly pinned to EU data centers (e.g., Frankfurt or Paris), we achieve deterministic data residency. We can physically and logically guarantee that no build logs, source code, or secrets leave the EU jurisdiction. This simplifies GDPR and local data sovereignty audits significantly.

### 4.2 Secrets Management
With cloud runners, secrets are injected into the runtime environment by the vendor. If a vendor has a security breach, there is theoretical exposure.
With self-hosted runners, we retain full custody of the runner agent software. While the injection mechanism remains similar, we can implement stricter controls, such as using a private HashiCorp Vault instance on-premise or in a dedicated VPC, with strict network policies preventing the runner from communicating with external C2 servers.

### 4.3 Attack Surface
**Risk:** Self-hosted runners introduce a new attack vector: **Runner Compromise**. If a malicious PR is merged (or executed with permissions), it could compromise the persistent runner instance, potentially allowing lateral movement if not properly isolated.
**Mitigation:**
*   **Ephemeral Containers:** Runners should run inside Docker/Kubernetes Pods that are destroyed after each job. No persistent state.
*   **Network Isolation:** Runners must have egress restricted to only allow communication with the Git provider and specific artifact stores.
*   **Least Privilege:** Runners should have minimal IAM roles, restricted to reading source code and writing to specific artifact buckets.

## 5. Operational Risks and Mitigation

The single most significant risk is **Operational Resilience** given the one-person platform team.

### 5.1 The "Bus Factor" Risk
If the Platform Engineer is unavailable (vacation, sick leave), who fixes a hung runner? Cloud runners handle this automatically. Self-hosted runners require human intervention.

**Mitigation Strategy:**
1.  **Kubernetes-based Runners:** Deploy runners as a deployment/StatefulSet in an existing Kubernetes cluster (if available) or a managed K8s service. This automates scaling and self-healing. If a pod dies, Kubernetes restarts it. This reduces manual maintenance from 15 hours/month to 2–4 hours/month.
2.  **Hybrid Approach:** Do not migrate 100% of workloads at once. Keep simple, non-critical jobs (e.g., linting, spell-check) on cloud runners. Move only high-cost and sensitive jobs to self-hosted.
3.  **Documentation & Runbooks:** Create a strict Runbook for common issues (e.g., "Runner stuck," "Dependency cache corruption") that a Senior Backend Developer can execute if the Platform Engineer is unavailable.

### 5.2 Performance Variance
Cloud runners are optimized by the vendor. Self-hosted runners may suffer from noisy neighbors if not properly isolated.
**Mitigation:** Use dedicated node groups for CI workloads to prevent interference from production workloads.

## 6. Recommendation

Based on the financial upside ($44k/year savings), the strategic necessity of strict EU data control, and the manageable operational burden via Kubernetes orchestration, **the company should proceed with a phased migration to self-hosted runners.**

We recommend a **Hybrid Model**:
1.  **Tier 1 (Cloud Runners):** Retain for lightweight, non-critical, and burst-traffic builds. This maintains a fallback for critical release days if the self-hosted cluster is under maintenance.
2.  **Tier 2 (Self-Hosted):** Migrate 80% of builds (all builds >10 minutes and all builds accessing internal secrets) to self-hosted runners running in EU-regional Kubernetes clusters.

## 7. Migration Plan (12 Weeks)

### Phase 1: Architecture & Provisioning (Weeks 1–4)
*   **Week 1:** Finalize infrastructure choice. Select an EU cloud provider (e.g., AWS eu-central-1 or Hetzner). Set up a minimal Kubernetes cluster dedicated to CI workloads.
*   **Week 2:** Implement secrets management. Ensure the CI platform can securely pass tokens to the self-hosted runners via OIDC or encrypted environment variables.
*   **Week 3:** Deploy a proof-of-concept (PoC) runner. Build a simple "Hello World" pipeline to verify connectivity, logging, and artifact upload.
*   **Week 4:** Establish monitoring. Set up alerts for runner downtime, queue depth, and failed jobs. Define the "Definition of Done" for a runner instance.

### Phase 2: Pilot Migration (Weeks 5–8)
*   **Week 5:** Identify the top 3 most expensive build types (e.g., Integration Tests, Docker Image Build). Create a `self-hosted` label.
*   **Week 6:** Migrate one non-critical backend service to self-hosted runners. Monitor performance. Compare build times against cloud runners (target: <10% variance).
*   **Week 7:** Migrate a second service. Stress test by triggering 20 parallel builds. Validate Kubernetes autoscaling (HPA/Karpenter) to ensure runners spin up/down efficiently.
*   **Week 8:** Review incident logs from the pilot. Refine resource requests/limits (CPU/RAM) to prevent OOM (Out of Memory) kills. Optimize caching strategies (e.g., persistent Volume for `node_modules` or `pip` caches) to speed up builds.

### Phase 3: General Rollout & Optimization (Weeks 9–12)
*   **Week 9:** Migrate 50% of the remaining repositories to self-hosted runners. Prioritize high-volume repositories.
*   **Week 10:** Conduct a "Chaos Game Day." Simulate runner failures and network partitions. Train Senior Developers on basic triage (restarting a pod, clearing a stuck queue).
*   **Week 11:** Migrate the final 30% of heavy workloads. Keep 20% (lightweight jobs) on cloud runners as a safety valve.
*   **Week 12:** **Cutover & Decommissioning.** Reduce cloud CI budget to the minimum plan. Officially announce the new standard. Update internal documentation and runbooks.

## 8. Conclusion

Moving to self-hosted runners transforms the CI pipeline from a variable-cost operational expense into a controlled capital expense with significant long-term savings. For a 40-person company with 9,000 daily CI minutes, the cost differential is too large to ignore. Furthermore, it aligns perfectly with the EU data residency mandate, reducing compliance friction.

While the operational risk is heightened by a small platform team, the use of Kubernetes for orchestration and a hybrid fallback strategy makes this transition safe and sustainable. We request approval to begin Phase 1 provisioning immediately, with a budget allocation of $500/month for the initial test cluster infrastructure.

**Approvals Required:**
*   [ ] CTO Technical Sign-off
*   [ ] CFO Budget Approval (Infrastructure CAPEX/OPEX adjustment)
*   [ ] Security Lead Compliance Review