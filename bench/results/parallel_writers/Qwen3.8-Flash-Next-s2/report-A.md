# Technical Analysis and Strategic Recommendation: Migration from Cloud-Hosted to Self-Hosted CI/CD Runners

**To:** Executive Management Team
**From:** Infrastructure & Platform Engineering Department
**Date:** October 26, 2023
**Subject:** Evaluation of CI/CD Infrastructure Transition: Cloud-Hosted vs. Self-Hosted Runners

## 1. Executive Summary

This report evaluates the viability of transitioning the company’s Continuous Integration (CI) infrastructure from cloud-hosted runners to a self-hosted runner architecture. Currently, the organization spends approximately $6,400 USD monthly on CI services for a workforce of 40 developers generating ~9,000 CI minutes per working day. The proposed transition aims to address three critical areas: cost optimization, operational control, and compliance with strict EU data residency security policies.

While cloud-hosted runners offer convenience and zero-maintenance benefits, the current cost-per-minute model is unsustainable at our scale, and the shared infrastructure model introduces potential compliance risks regarding data residency. This analysis concludes that a hybrid approach—retaining cloud runners for ephemeral, low-risk tasks while migrating core pipeline stages to EU-based self-hosted runners—is the optimal strategic path. The projected cost savings are estimated at 40–60% annually, with significant improvements in build speed and security posture.

## 2. Current Situation Analysis

### 2.1 Operational Metrics
The engineering team consists of 40 software engineers working across multiple product lines. The development lifecycle relies heavily on automated testing and building, with the following usage patterns:
*   **Volume:** ~9,000 CI minutes per working day (assuming 20 working days, ~180,000 minutes/month).
*   **Build Duration:** Individual jobs range from 12 to 25 minutes, indicating heavy computational loads, likely involving large-scale compilation, integration testing, or Docker image builds.
*   **Concurrency:** High concurrency during peak hours (10:00–16:00 CET) leads to queuing delays on shared infrastructure.

### 2.2 Current Infrastructure
The current setup utilizes fully managed cloud-hosted runners (e.g., GitHub Actions or GitLab Shared Runners). These are ephemeral, shared virtual machines spun up per job.
*   **Pros:** Zero maintenance, automatic scaling, immediate availability.
*   **Cons:** Pay-per-minute pricing model, lack of caching persistence, potential network latency, and opaque infrastructure location.

### 2.3 The Compliance Constraint
The company’s security policy mandates that all sensitive data and secrets must remain within the European Union (EU) jurisdiction. Cloud-hosted runners typically operate in multi-tenant environments across global regions. While providers often offer region-pinning options, the underlying hardware abstraction and shared resource model make it difficult to provide cryptographic or procedural proof of absolute data isolation required by strict GDPR and internal security audits.

## 3. Cost Analysis

### 3.1 Current Cost Structure
At a monthly spend of $6,400 USD, the annual cost for CI infrastructure is **$76,800 USD**.
Breaking this down by usage:
*   Monthly Minutes: ~180,000
*   Average Cost Per Minute: ~$0.036
*   Context: This rate is typical for standard CPU/low-RAM instances. If the 12–25 minute builds involve high-CPU or high-memory specifications (e.g., for Java compilation or large container builds), the effective rate is likely higher, meaning we are overpaying for underutilized resources.

### 3.2 Self-Hosted Cost Model
Migrating to self-hosted runners shifts the expense from OpEx (operational expenditure) to a mix of CapEx (capital expenditure) and OpEx.
*   **Infrastructure:** Provisioning 4–8 high-performance dedicated instances (e.g., bare-metal or dedicated cloud instances like Hetzner, OVH, or AWS EC2 in EU regions) with reserved pricing.
*   **Maintenance:** The 1.0 FTE Platform Engineer will be responsible for OS patching, runner agent updates, and disk cleanup.
*   **Storage:** Persistent caching storage (SSD/NVMe) is required to reduce build times.

**Projected Savings:**
1.  **Compute Efficiency:** Self-hosted runners allow for persistent caching of dependencies (Maven/Gradle/npm caches, Docker layer caches). This is projected to reduce actual compute time by 20–30%.
2.  **Pricing Model:** Moving from pay-per-minute to reserved instances eliminates the premium for ephemeral provisioning.
3.  **Estimate:** Conservative estimates suggest a reduction in direct infrastructure costs from $6,400/month to ~$2,500–$3,000/month for equivalent or superior performance.
4.  **Total Impact:** Annual savings of **$30,000–$40,000 USD**.

## 4. Security and Compliance

### 4.1 Data Residency and EU Sovereignty
The current cloud-hosted setup poses a subtle but significant risk. Even if runners are region-pinned, the orchestration control plane and logs may traverse jurisdictions outside the EU. Furthermore, shared runners mean that disk remnants from previous tenants (on the same physical host) could theoretically be vulnerable to side-channel attacks or improper sanitization.

**Self-Hosted Advantage:**
*   **Sovereignty Control:** By selecting EU-based data centers (e.g., Frankfurt, Amsterdam, Paris), the company gains contractual and technical assurance of data residency.
*   **Air-Gapping Potential:** Runners can be placed in private VPCs with no direct outbound internet access, whitelisting only necessary package repositories and internal artifact registries. This strictly adheres to the "secrets stay in EU" policy by minimizing the attack surface.

### 4.2 Credential Security
Cloud-hosted runners rely on OIDC tokens or short-lived credentials. While secure, they depend entirely on the vendor’s security implementation.
Self-hosted runners allow for the use of **Vault** or **HashiCorp Vault Agent** injection, where secrets are injected directly into the memory of the build process and never touch the disk. This aligns with zero-trust security principles.

## 5. Operational Implications

### 5.1 Performance and Caching
Cloud runners are ephemeral; every job starts from a "cold" state unless complex manual caching steps are implemented. This results in redundant dependency downloads.
*   **Self-Hosted Benefit:** Persistent local caches drastically reduce the 12–25 minute build times. A 20% reduction in build time increases developer productivity by reducing context-switching and wait times.

### 5.2 The "Bus Factor" and Maintenance Burden
The most significant risk of this migration is the concentration of knowledge and labor. The company has **only one** Platform Engineer.
*   **Risk:** If this engineer is unavailable (vacation, sick leave, burnout), the CI pipeline could degrade or fail. There is no backup for debugging runner agent issues, disk space exhaustion, or OS-level incompatibilities.
*   **Mitigation:** The infrastructure must be **Infrastructure as Code (IaC)**. Using Ansible or Terraform to provision and configure runners ensures that a new server can be spun up and registered in <30 minutes. Documentation must be exhaustive.

### 5.3 Scalability
Cloud runners scale infinitely. Self-hosted runners do not.
*   **Challenge:** During code freeze periods or major release launches, parallelism needs may spike by 300%.
*   **Solution:** A hybrid scaling strategy. Use static self-hosted runners for 80% of steady-state workloads. Implement an auto-scaling group of "burst" runners (using cloud APIs) that spin up only when queue depth exceeds a threshold. This balances cost with scalability.

## 6. Risk Assessment

| Risk Category | Description | Probability | Impact | Mitigation Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **Operational** | Single point of failure (1 Engineer) | High | Critical | Implement IaC; Cross-train 1 DevOps-minded developer; Use managed orchestration layers. |
| **Security** | Unpatched OS on runners | Medium | High | Automated patching via Ansible; Short-lived runner lifecycles (recycle every 7 days). |
| **Financial** | Hidden costs (Data egress, Storage) | Low | Medium | Monitor data transfer; Use internal artifact registry to reduce egress. |
| **Technical** | Build environment drift | Medium | Medium | Use Docker-in-Docker or Container-based runners to ensure consistency. |

## 7. Strategic Recommendation

**Recommendation: Proceed with a Hybrid Migration to Self-Hosted Runners.**

The current cost structure is inefficient, and the security posture is suboptimal for a company with strict EU data requirements. The move to self-hosted infrastructure is justified by:
1.  **Cost Efficiency:** ~45% reduction in annual CI spend.
2.  **Compliance:** Full control over data residency and physical infrastructure location.
3.  **Performance:** Faster builds via persistent caching, improving developer velocity.

**Caveat:** The single engineer constraint is the primary risk. The migration must prioritize automation and self-healing capabilities. If the platform engineer leaves, the system must be restorable by another senior developer within 2 hours.

## 8. Migration Plan

We propose a 12-week phased rollout to minimize disruption to the 40-person engineering team.

### Phase 1: Preparation and Pilot (Weeks 1–3)
*   **Infrastructure Setup:** Provision 2 high-spec dedicated servers in an EU region (e.g., Hetzner Cloud in Falkenstein, Germany).
*   **Configuration Management:** Develop Ansible playbooks to install the runner agent, configure Docker, and set up security hardening (UFW, fail2ban).
*   **Security Integration:** Integrate with the company’s Secret Manager (e.g., Vault) to ensure no secrets are stored in `config.yml`.
*   **Pilot Group:** Invite 5 senior engineers with complex builds to use the new runners.
*   **Metric Baseline:** Record current build times and success rates for the pilot group.

### Phase 2: Validation and Tooling (Weeks 4–6)
*   **Caching Implementation:** Implement shared persistent caches for dependencies (npm, Maven, pip) and Docker layers.
*   **Observability:** Set up monitoring (Prometheus/Grafana) to track runner CPU, memory, and disk usage.
*   **Feedback Loop:** Collect feedback from the pilot group regarding stability and speed.
*   **Auto-Scaling Prototype:** Implement a script that spins up a temporary cloud runner if the self-hosted queue exceeds 3 jobs.

### Phase 3: Gradual Rollout (Weeks 7–10)
*   **Team Rotation:** Migrate 10% of the remaining engineering team per week.
*   **Repo Migration:** Update CI configuration files (`.github/workflows` or `.gitlab-ci.yml`) to target the `self-hosted` label.
*   **Fallback Mechanism:** Maintain a flag in CI scripts to allow easy reversion to cloud runners if critical failures occur.

### Phase 4: Full Migration and Decommission (Weeks 11–12)
*   **Full Scale:** All repositories default to self-hosted runners.
*   **Cloud Runner Restriction:** Restrict cloud runners to only those repositories explicitly requiring them (e.g., open-source projects with external contributors).
*   **Cost Audit:** Review final invoices to validate savings.
*   **Disaster Recovery Test:** Conduct a fire-drill: destroy a runner server and measure time-to-recovery using the IaC scripts.

## 9. Conclusion

Moving to self-hosted runners is a technically sound and financially beneficial decision for a 40-person company with our volume. It transforms CI from a variable cost center into a fixed, predictable infrastructure asset while satisfying critical EU security mandates.

However, success depends entirely on disciplined engineering practices. We cannot treat self-hosted runners as a "set and forget" utility. The 1.0 FTE Platform Engineer must be supported by a culture of Infrastructure as Code and shared ownership among senior developers. We recommend the Board approve the budget for the initial hardware provisioning and the associated 12-week project timeline.

---

**Appendix A: Technical Specifications for Proposed Runners**
*   **OS:** Ubuntu 22.04 LTS (Hardened)
*   **CPU:** 16 vCPUs (Intel/AMD dedicated cores)
*   **RAM:** 64 GB DDR5
*   **Storage:** 500 GB NVMe SSD (for cache persistence)
*   **Network:** Private VLAN, No Public IP (NAT Gateway for outbound)