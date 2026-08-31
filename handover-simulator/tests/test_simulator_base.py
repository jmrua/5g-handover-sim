import os
from dataclasses import dataclass

import pandas as pd
import pytest

from scoring import calculate_algorithm_score
from simulator_base import AlgorithmConfig, HandoverAlgorithm, SimulationContext


def make_ue_row(gnodeb, throughput=10.0e6, latency=0.01, rx_packets_diff=100,
                 lost_packets=1, tx_bytes_diff=2000, tx_packets_diff=20,
                 rx_bytes_diff=1500, jitter=0.001):
    return {
        "GNodeB": gnodeb,
        "Throughput": throughput,
        "Latency": latency,
        "RxPacketsDiff": rx_packets_diff,
        "LostPackets": lost_packets,
        "TxBytesDiff": tx_bytes_diff,
        "TxPacketsDiff": tx_packets_diff,
        "RxBytesDiff": rx_bytes_diff,
        "Jitter": jitter,
    }


@dataclass
class DummyConfig(AlgorithmConfig):
    connected_gnb: int = 0


class DummyAlgorithm(HandoverAlgorithm):
    """Every UE stays connected to config.connected_gnb for every interval."""

    @property
    def name(self):
        return "DUMMY"

    def generate_ue_results(self):
        ctx = self.context
        rows = [make_ue_row(self.config.connected_gnb) for _ in ctx.intervals]
        return [pd.DataFrame(rows) for _ in range(ctx.nUEs)]


def make_context(tmp_path, scenario, nUEs=2, nGnbs=2, intervals=(0, 1)):
    return SimulationContext(
        nUEs=nUEs, debug=False, traces_sim_folder=str(tmp_path), nGnbs=nGnbs,
        interval=0.1, simDataframes=None, intervals=list(intervals),
        scenario=scenario, packetSize=100, penalty_dict={},
    )


def test_handover_algorithm_cannot_be_instantiated_directly():
    with pytest.raises(TypeError):
        HandoverAlgorithm(None, None)


def test_subclass_missing_generate_ue_results_is_still_abstract():
    class MissingMethod(HandoverAlgorithm):
        @property
        def name(self):
            return "MISSING"

    with pytest.raises(TypeError):
        MissingMethod(None, None)


def test_subclass_missing_name_is_still_abstract():
    class MissingName(HandoverAlgorithm):
        def generate_ue_results(self):
            return []

    with pytest.raises(TypeError):
        MissingName(None, None)


def test_algorithm_config_subclass_is_a_plain_dataclass():
    config = DummyConfig(connected_gnb=1)
    assert isinstance(config, AlgorithmConfig)
    assert config.connected_gnb == 1


def test_run_creates_results_folder_named_after_algorithm(tmp_path, scenario):
    ctx = make_context(tmp_path, scenario)
    DummyAlgorithm(ctx, DummyConfig(connected_gnb=0)).run()

    results_folder = tmp_path / "results" / "DUMMY"
    assert (results_folder / "ue-ideal" / "UE-0.csv").exists()
    assert (results_folder / "ue-ideal" / "UE-1.csv").exists()
    assert (results_folder / "gnb" / "GNB-0.csv").exists()
    assert (results_folder / "gnb" / "GNB-1.csv").exists()
    assert (results_folder / "ue-restricted" / "UE-0.csv").exists()
    assert (results_folder / "ue-restricted" / "UE-1.csv").exists()
    assert (results_folder / "scenario.csv").exists()
    assert (results_folder / "scenario-score.txt").exists()


def test_run_ue_ideal_csv_matches_generate_ue_results(tmp_path, scenario):
    ctx = make_context(tmp_path, scenario)
    DummyAlgorithm(ctx, DummyConfig(connected_gnb=0)).run()

    ue0 = pd.read_csv(tmp_path / "results" / "DUMMY" / "ue-ideal" / "UE-0.csv")
    assert len(ue0) == len(ctx.intervals)
    assert (ue0["GNodeB"] == 0).all()


def test_run_gnb_aggregation_reflects_connected_ues(tmp_path, scenario):
    ctx = make_context(tmp_path, scenario)
    DummyAlgorithm(ctx, DummyConfig(connected_gnb=0)).run()

    gnb0 = pd.read_csv(tmp_path / "results" / "DUMMY" / "gnb" / "GNB-0.csv")
    gnb1 = pd.read_csv(tmp_path / "results" / "DUMMY" / "gnb" / "GNB-1.csv")
    # both UEs connected to gNB 0 for every interval, gNB 1 never used
    assert (gnb0["ConnectedUEs"] == 2).all()
    assert (gnb1["ConnectedUEs"] == 0).all()


def test_run_scenario_csv_has_one_row_per_interval(tmp_path, scenario):
    ctx = make_context(tmp_path, scenario, intervals=(0, 1, 2))
    DummyAlgorithm(ctx, DummyConfig(connected_gnb=0)).run()

    scenario_results = pd.read_csv(tmp_path / "results" / "DUMMY" / "scenario.csv")
    assert len(scenario_results) == 3
    assert list(scenario_results["Time"]) == [0, 1, 2]


def test_run_returns_score_matching_calculate_algorithm_score(tmp_path, scenario):
    ctx = make_context(tmp_path, scenario)
    score = DummyAlgorithm(ctx, DummyConfig(connected_gnb=0)).run()

    scenario_results = pd.read_csv(tmp_path / "results" / "DUMMY" / "scenario.csv")
    expected_score = calculate_algorithm_score(scenario_results)
    assert score == expected_score

    score_file = tmp_path / "results" / "DUMMY" / "scenario-score.txt"
    assert score_file.read_text() == str(score)
