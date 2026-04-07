# Surgical Robot Autonomy: Taxonomy, Technology, and Regulatory Landscape

## Overview

This document provides context on the levels of autonomy in surgical robotics,
the current research landscape for autonomous surgical systems, and the
regulatory framework governing their clinical deployment in the United States.
This context motivates the design decisions in SurgBot-IL.

---

## 1. Levels of Surgical Robot Autonomy

The most widely cited taxonomy for surgical robot autonomy was established by
Yang et al. (2017) in *Science Robotics*, adapting the SAE automotive autonomy
levels to the surgical domain.

### The Yang et al. Six-Level Taxonomy

| Level | Name | Description | Human Role |
|:-----:|------|-------------|------------|
| **0** | No Autonomy | Robot passively transmits surgeon's motions (tele-operation) | Full control |
| **1** | Robot Assistance | Robot provides tremor filtering, motion scaling, haptic guidance | Primary control |
| **2** | Task Autonomy | Robot autonomously executes specific, bounded subtasks on request | Supervision |
| **3** | Conditional Autonomy | Robot executes task sequences; handles routine variations autonomously | Monitoring |
| **4** | High Autonomy | Robot autonomously performs full procedures; calls for human in exceptional cases | Exception handling |
| **5** | Full Autonomy | Robot executes entire procedure without human involvement | None (pre-procedure consent) |

### Current Clinical Reality (2024)

**All commercially deployed surgical robots operate at Level 0–1:**
- Intuitive Surgical da Vinci (Levels 0–1): Master-slave tele-operation with
  optional motion scaling and tremor filtering
- J&J Ottava (Level 0–1): Designed for improved ergonomics and dexterity
- Medtronic Hugo RAS (Level 0–1): Multi-port laparoscopic system
- Stryker Mako (Level 1–2): Bone-cutting boundary enforcement for arthroplasty
  (the closest current system to Level 2)

**Level 2 research targets** (the focus of SurgBot-IL):
- Tissue retraction / instrument positioning
- Clip application during laparoscopic cholecystectomy
- Suture needle driving and passing
- Peg transfer and ring manipulation (surgical training tasks)

### Research Maturity by Autonomy Level

| Level | Research Status | Example Systems |
|:-----:|----------------|-----------------|
| 0–1 | Commercially deployed | da Vinci, Ottava, Hugo RAS |
| 2 | Active research; prototype demonstrations | STAR (Smart Tissue Autonomous Robot), SurRoL |
| 3 | Early research; simulation only | SurgBot-IL, OpenVLA-Surgery |
| 4–5 | Theoretical; no demonstrated systems | — |

---

## 2. The STAR System: A Level 2 Milestone

The most significant demonstration of Level 2 surgical autonomy to date is the
**STAR (Smart Tissue Autonomous Robot)** developed at Children's National
Hospital and Johns Hopkins University.

In 2022, STAR performed laparoscopic small bowel anastomosis (reconnecting cut
intestine) autonomously in a porcine model, outperforming human surgeons on
several consistency metrics (Saeidi et al., *Science Robotics*, 2022).

STAR uses:
- Near-infrared fluorescence markers for tissue tracking
- Trajectory planning and force-controlled suture placement
- Human oversight with intervention capability

This demonstration establishes that **Level 2 autonomy is technically feasible
for specific, well-scoped surgical subtasks** with current technology.

---

## 3. Imitation Learning's Role in Surgical Autonomy

### Why Rule-Based Programming Is Insufficient

Early autonomous surgical systems used hand-crafted controllers with explicit
suture placement trajectories. These systems are brittle and fail when:
- Tissue geometry deviates from the template
- Tool-tissue interactions alter the surgical field
- Multiple valid approaches exist for the same subtask

Imitation learning addresses these limitations by learning to generalise from
expert demonstrations, capturing the implicit procedural knowledge that
surgeons accumulate through years of training.

### The JIGSAWS Contribution

The JIGSAWS dataset (Gao et al., 2014) was the first large-scale structured
dataset of surgical demonstrations with:
- Kinematic recordings from the da Vinci system
- Synchronized video from endoscope and overhead cameras
- Gesture-level segmentation labels
- Skill-level annotations

It remains the standard benchmark for surgical imitation learning research
and established the LOSO evaluation protocol that SurgBot-IL follows.

### Data Scale Requirements

Unlike standard manipulation benchmarks (RoboMimic: ~500 demos, ALOHA: ~50
demos per task), surgical tasks may require substantially more demonstrations
due to high task variability and safety requirements. Estimates for clinical
deployment:

| Application | Estimated Demos Needed | Source |
|-------------|:----------------------:|--------|
| Suture placement (research) | 50–500 | Current JIGSAWS-scale |
| Clip application (clinical) | 5,000–50,000 | Industry estimate |
| Anastomosis (clinical) | 50,000–500,000 | Expert consensus |

The da Vinci 5 system (Intuitive Surgical, released 2024) includes expanded
data recording capabilities and cloud infrastructure for aggregating procedural
data across institutions — directly enabling the large-scale demonstration
collection required for imitation learning at clinical scale.

---

## 4. FDA Regulatory Landscape for Autonomous Surgical Systems

### Current Regulatory Framework

The FDA regulates surgical robots as Class II or Class III medical devices
under 21 CFR Part 880. Current cleared surgical systems are tele-operated
and are regulated as "remote-controlled minimally invasive surgical systems."

There is no established regulatory pathway for autonomous surgical systems
at Level 2 or above. The FDA has issued guidance documents that apply:

**Relevant FDA Guidance:**
1. *Artificial Intelligence and Machine Learning (AI/ML)-Based Software as a
   Medical Device (SaMD) Action Plan* (2021) — Establishes a framework for
   AI/ML-based medical devices with continuous learning.

2. *Marketing Submission Recommendations for a Predetermined Change Control
   Plan for Artificial Intelligence/Machine Learning-Enabled Device Software
   Functions* (2024 Draft Guidance) — Addresses devices that update their
   AI/ML algorithms post-clearance.

3. *Surgical Robots — General Requirements and Recommendations for Surgical
   Robot Performance* (ISO 10218, IEC 62443 adaptation in progress) — Safety
   standards for robotic surgical systems.

### Key Regulatory Challenges

**1. The Black Box Problem**

Deep learning policy networks (CNNs, Transformers) are opaque. The FDA requires
that manufacturers demonstrate:
- Device performance is predictable and characterisable
- Failure modes are understood and bounded
- Post-market surveillance can detect performance degradation

SurgBot-IL addresses this through the policy analysis toolkit
(`src/evaluation/policy_analysis.py`), which provides:
- Action distribution characterisation
- Failure mode taxonomy
- OOD detection (uncertainty quantification)
- Compounding error analysis

**2. Training Data Validation**

For AI-based devices, the FDA requires:
- Demonstration that training data is representative of the intended use population
- Data quality standards (annotation accuracy, demographic diversity)
- Train/test separation procedures

The LOSO evaluation protocol in SurgBot-IL directly aligns with FDA's
requirements for generalisation across patient/surgeon populations.

**3. Performance Characterisation**

The FDA requires that the performance of an autonomous surgical system be
characterised across:
- Expected operating conditions (tissue types, anatomy variation)
- Edge cases and failure modes
- Degradation modes (out-of-distribution inputs)

SurgBot-IL's surgical metrics module (`src/evaluation/surgical_metrics.py`)
provides the kinematic-based characterisation (path length, jerk, OSATS proxy)
that would form part of a regulatory submission's performance profile.

**4. Human Oversight**

Current FDA guidance strongly implies that surgical AI systems must maintain
meaningful human oversight (corresponding to Yang Level 2–3). Systems that
operate without surgeon supervision would face substantial additional scrutiny.

SurgBot-IL's DAgger implementation includes the safety constraint framework
(`src/models/dagger.py: SafetyConstraints`) that enforces workspace limits
and force thresholds — a necessary (though not sufficient) component of a
safety case for regulatory submission.

### Regulatory Pathway for Level 2 Systems

The most plausible near-term regulatory pathway for a Level 2 autonomous
surgical subtask system (e.g., autonomous clip placement):

1. **510(k) Premarket Notification:** For systems that are substantially
   equivalent to legally marketed predicate devices (existing surgical
   robots). This would apply if the autonomous function is a narrowly bounded
   extension of existing tele-operated systems.

2. **De Novo Classification:** For novel devices without a clear predicate.
   More rigorous than 510(k) but establishes a new device category. Expected
   for first-of-kind autonomous surgical systems.

3. **Premarket Approval (PMA):** Required for Class III devices with significant
   risk. Full clinical trial evidence required. Expected for Level 3+ systems.

**Timeline estimate:** Industry observers expect the first FDA-cleared Level 2
surgical autonomy system (single bounded subtask) within 5–7 years (2029–2031),
contingent on demonstration of comparable safety and efficacy to expert human
surgeons.

---

## 5. Industry Landscape

### Intuitive Surgical (da Vinci 5)

- Market leader in robotic surgery (over 8 million procedures performed)
- da Vinci 5 (launched 2024): enhanced force sensing, improved compute platform
- Extensive research agenda in AI-assisted surgery, gesture recognition,
  workflow analysis
- Published research interest in VLA models and imitation learning for
  surgical autonomy

### Johnson & Johnson MedTech (Ottava)

- Next-generation robotic surgery platform targeting laparoscopic procedures
- Emphasis on simplified setup, advanced visualisation, cloud connectivity
- Active R&D in computer vision and autonomous subtask execution

### Medtronic (Hugo RAS)

- Modular, cloud-connected robotic surgery system
- Launched in EU (CE Mark 2021), pursuing FDA clearance
- Research focus on data-driven workflow optimisation and instrument tracking

### Stryker (Mako SmartRobotics)

- Orthopedic focus: total knee, hip, shoulder arthroplasty
- Mako is the most deployed Level 1–2 system commercially
- Demonstrates that bounded haptic autonomy (cutting boundary enforcement)
  is clinically acceptable and commercially successful
- Provides a regulatory precedent for limited surgical autonomy

### Academic Research Leaders

| Institution | Notable Work |
|-------------|-------------|
| Johns Hopkins | JIGSAWS, STAR system, surgical gesture recognition |
| Stanford | ACT (Zhao et al.), bimanual manipulation |
| Carnegie Mellon | Diffusion Policy (Chi et al.), foundational IL research |
| UC San Diego | dVRL simulation, sim-to-real for surgical robots |
| CUHK | SurRoL simulation platform |
| UCL/Imperial | Surgical autonomy taxonomy (Yang et al.), soft tissue manipulation |

---

## 6. Ethical Considerations

### Accountability and Liability

When an autonomous surgical action causes harm, who is liable — the surgeon,
the hospital, the device manufacturer, or the AI system's developers?
Current legal frameworks do not clearly address this question for Level 2+
systems. Regulatory clearance of autonomous surgical devices will likely
require:
- Clear delineation of human vs. autonomous decision scope
- Mandatory human oversight mechanisms
- Incident reporting requirements

### Informed Consent

Patients have the right to know when autonomous systems are involved in their
care. Level 2 surgical autonomy raises questions about what constitutes adequate
disclosure and whether patients can meaningfully consent to autonomous subtask
execution.

### De-Skilling of Surgeons

A concern raised by surgical educators is that widespread deployment of
autonomous surgical systems could reduce opportunities for trainees to develop
manual skills. This is particularly acute for routine subtasks (needle driving,
knot tying) that are currently used to train residents.

Counterargument: autonomous systems could take over simple, high-repetition
tasks while reserving complex decision-making for the human surgeon, potentially
improving training quality by focusing limited resident time on high-complexity
portions of procedures.

---

## 7. Key Takeaways for SurgBot-IL

1. **Level 2 autonomy is the near-term target.** Bounded subtask automation
   (needle driving, clip placement) is technically tractable with current
   imitation learning methods and is the most plausible target for regulatory
   clearance within 5–10 years.

2. **Data is the limiting factor.** JIGSAWS-scale data (40–50 demos per task)
   is insufficient for clinical deployment. The da Vinci 5's data infrastructure
   and federated learning across institutions will be critical.

3. **Multi-modal action distributions matter.** Surgical tasks have inherent
   mode variability (multiple valid approaches). Diffusion Policy's demonstrated
   advantage over BC on JIGSAWS tasks reflects this clinical reality.

4. **Safety and interpretability are regulatory requirements.** Safety
   constraints, uncertainty quantification, failure mode characterisation, and
   performance monitoring are not optional — they are the regulatory baseline
   for any autonomous surgical system.

5. **VLA models are strategically positioned.** Language-conditioned policies
   that integrate with surgical workflow management systems represent the most
   realistic path to clinical deployment, allowing fine-grained control over
   autonomous behaviour through natural language instructions.

---

## References

- Yang, G-Z. et al. "Medical Robotics — Regulatory, Ethical, and Legal
  Considerations for Increasing Levels of Autonomy." *Science Robotics* 2,
  eaam8638 (2017). https://doi.org/10.1126/scirobotics.aam8638

- Saeidi, H. et al. "Autonomous Robotic Laparoscopic Surgery for Intestinal
  Anastomosis." *Science Robotics* 7, eabj2908 (2022).
  https://doi.org/10.1126/scirobotics.abj2908

- Gao, Y. et al. "JHU-ISI Gesture and Skill Assessment Working Set (JIGSAWS):
  A Surgical Activity Dataset for Human Motion Modeling."
  *MICCAI Workshop MBIA*, 2014.

- FDA. "Artificial Intelligence and Machine Learning (AI/ML)-Based Software as
  a Medical Device (SaMD) Action Plan." (2021).
  https://www.fda.gov/media/145022/download

- FDA. "Marketing Submission Recommendations for a Predetermined Change Control
  Plan for AI/ML-Enabled Device Software Functions." (2024 Draft).
  https://www.fda.gov/regulatory-information/search-fda-guidance-documents

- Intuitive Surgical. "da Vinci 5 Technical White Paper." (2024).
  https://www.intuitive.com/en-us/products-and-services/da-vinci/5

- Martin, J.A. et al. "Objective Structured Assessment of Technical Skill
  (OSATS) for Surgical Residents." *British Journal of Surgery* 84,
  273–278 (1997).
