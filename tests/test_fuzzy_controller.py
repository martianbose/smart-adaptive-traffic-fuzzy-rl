from traffic_fuzzy_rl import CorridorSimulation, EmergencyOverride, FuzzyController, RLAdapter

def test_worked_example():
    out = FuzzyController().recommend(9.0, 4.0, 12.0)
    assert out["mode"] == "mamdani"
    assert abs(float(out["extension_s"]) - 4.24) < 0.35

def test_emergency_overrides():
    c = FuzzyController()
    assert c.recommend(2, 2, 5, EmergencyOverride(active_approach=True))["extension_s"] == 15.0
    assert c.recommend(18, 3, 7, EmergencyOverride(other_approach=True))["extension_s"] == -5.0

def test_corridor_rl():
    sim = CorridorSimulation(rl_adapter=RLAdapter())
    for _ in range(10):
        sim.step(arrival_rate_ns=0.73, arrival_rate_ew=0.20, discharge_rate=0.45, use_rl=True)
    assert len(sim.history) == 40
