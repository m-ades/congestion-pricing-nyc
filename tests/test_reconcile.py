import pandas as pd

import reconcile_benchmarks as rb


def test_normalize_name_handles_abbreviations_and_route_order():
    assert rb.normalize_name("Cathedral Pkwy (110 St) (C,B)") == rb.normalize_name("Cathedral Pkwy (110 St) (B,C)")
    assert rb.normalize_name("86 St. (4,5,6)") == rb.normalize_name("86 St (4,5,6)")
    assert rb.normalize_name("East 149 St (6)") == rb.normalize_name("E 149 St (6)")
    assert rb.normalize_name("5 Av - 59 St") == rb.normalize_name("5 Av-59 St")


def test_crosswalk_orders_manual_exact_cross_borough_and_fuzzy():
    official = pd.DataFrame({
        "official_name": ["A St (1)", "Halsey St (L)", "West 8 St-New York Aquarium (F,Q)", "Nowhere (Z)",
                          "Times Sq-42 St (N,Q,R,S,W,1,2,3,7)/42 St (A,C,E)/Bryant Pk (B,D,F,M)/5 Av (7)"],
        "borough": ["Manhattan", "Brooklyn", "Brooklyn", "Bronx", "Manhattan"]})
    stations = pd.DataFrame({
        "station_complex_id": ["1", "129", "57", "611", "609"],
        "station_complex": ["A St (1)", "Halsey St (L)", "W 8 St-NY Aquarium (F,Q)",
                            "Times Sq-42 St (N,Q,R,W,S,1,2,3,7)/42 St (A,C,E)", "Bryant Pk (B,D,F,M)/5 Av (7)"],
        "borough": ["Manhattan", "Queens", "Brooklyn", "Manhattan", "Manhattan"]})
    x = rb.crosswalk(official, stations).set_index("station_complex_id", drop=False)
    assert x.loc["1", "method"] == "exact"
    assert x.loc["129", "method"] == "exact, other borough"
    assert x.loc["57", "method"] == "fuzzy"
    assert set(x[x.method == "manual"].station_complex_id) == {"611", "609"}
    assert x[x.method == "unmatched"].official_name.tolist() == ["Nowhere (Z)"]
