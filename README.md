# Smart Adaptive Traffic Signal Decision Support System

Reference implementation and report archive for a hybrid Mamdani fuzzy logic + Q-learning adaptive traffic signal decision support system.

## Implemented Components
* FuzzyController (`src/traffic_fuzzy_rl/fuzzy_traffic_control.py`): 3 inputs, 27-rule Mamdani engine, centroid defuzzification, and deterministic emergency override
* RLAdapter: Q-learning adjustment layer over discretized states
* CorridorSimulation: 4-intersection discrete-time corridor model
* Parity fixtures (`tests/parity_fixtures.json`) and `pytest` suite

## Artifacts & Status
* Report: `reports/Fuzzy_Logic_Assignment_FINAL.pdf`
* Browser console (`web/adaptive_fuzzy_traffic_system.html`): Not yet committed in this starter checkout; add it to `web/` when available

## Quick Start
Run `PYTHONPATH=src pytest -v` from the repository root.

## Roadmap / Future Work
* Computer vision pipelines and live roadside CCTV camera integration
* Prerecorded traffic video ingestion, V2I/IoT telemetry, and multi-agent / DQN scaling

## System Architecture

```mermaid
flowchart TB
    CLI["CLI & Overrides"] --> FUZZ["Mamdani FuzzyController"]
    FUZZ --> RL["RLAdapter (Q-Learning)"]
    RL --> SIM["CorridorSimulation (4 junctions)"]
    FUZZ --> TESTS["pytest + parity_fixtures.json"]
    TESTS --> CI["GitHub Actions CI"]
    PDF["reports/Fuzzy_Logic_Assignment_FINAL.pdf"] --> CI
```
