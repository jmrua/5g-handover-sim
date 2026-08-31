#!/usr/bin/env python3
# encoding: UTF-8
"""Abstract base class for handover algorithms.

A new algorithm only needs to subclass HandoverAlgorithm, implement
`name` and `generate_ue_results`, and call `run()`. Everything else
(results folder layout, gNB aggregation, restricted-throughput
recalculation, scenario aggregation, scoring, CSV output) is handled
by the base class, mirroring the pipeline already duplicated across
simulator_3gpp.py, simulator_3gpp_rel16.py, simulator_sbgh.py and
simulator_gti_dqn.py.

Example:

    @dataclass
    class MyAlgorithmConfig(AlgorithmConfig):
        threshold: float

    class MyAlgorithm(HandoverAlgorithm):
        @property
        def name(self):
            return "MY_ALGO"

        def generate_ue_results(self):
            # algorithm-specific per-UE decision logic
            return [pd.DataFrame(...) for ue in range(self.context.nUEs)]

    context = SimulationContext(nUEs=5, debug=False, traces_sim_folder=".",
                                 nGnbs=3, interval=0.1, simDataframes=frames,
                                 intervals=intervals, scenario=scenario,
                                 packetSize=1000, penalty_dict={})
    score = MyAlgorithm(context, MyAlgorithmConfig(threshold=0.5)).run()
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
import logging
import os

import pandas as pd

from simulator_common import simulate_gnb, simulate_user_restricted
from scoring import calculate_algorithm_score


@dataclass
class SimulationContext:
    """Parameters shared by every handover algorithm."""
    nUEs: int
    debug: bool
    traces_sim_folder: str
    nGnbs: int
    interval: float
    simDataframes: object
    intervals: object
    scenario: dict
    packetSize: int
    penalty_dict: dict


class AlgorithmConfig(ABC):
    """Marker base for algorithm-specific parameters.

    Each algorithm defines its own dataclass subclassing this one
    (e.g. Hys/A3Offset/TTT for a 3GPP-style algorithm, alpha/beta for
    a scoring-based one) instead of growing one shared parameter list.
    """
    pass


# Aggregation rule applied to each gNB-result column when the base
# class rolls per-gNB interval data up into the scenario-wide result.
_SCENARIO_AGGREGATION = {
    "Throughput": "sum",
    "TxPacketsAcc": "sum",
    "TxBytesAcc": "sum",
    "TxBytesDiff": "sum",
    "TxPacketsDiff": "sum",
    "RxBytesAcc": "sum",
    "RxPacketsAcc": "sum",
    "RxBytesDiff": "sum",
    "RxPacketsDiff": "sum",
    "Latency": "mean",
    "Jitter": "mean",
    "LostPackets": "sum",
    "ConnectedUEs": "sum",
    "MeanThroughput": "mean",
    "PLostPackets": "mean",
}


class HandoverAlgorithm(ABC):
    """Template method base class for handover algorithms.

    Subclasses implement the decision logic (`generate_ue_results`);
    `run()` drives the shared post-processing pipeline and returns the
    scenario score.
    """

    def __init__(self, context: SimulationContext, config: AlgorithmConfig):
        self.context = context
        self.config = config

    @property
    @abstractmethod
    def name(self) -> str:
        """Short tag identifying the algorithm (used as the results subfolder name)."""
        raise NotImplementedError

    @abstractmethod
    def generate_ue_results(self) -> list:
        """Run the algorithm-specific per-UE decision logic.

        Returns a list of pandas DataFrames, one per UE, each with one
        row per simulation interval and (at minimum) the columns
        consumed by simulator_common.simulate_gnb: GNodeB, Throughput,
        Latency, TxBytesDiff, TxPacketsDiff, RxBytesDiff,
        RxPacketsDiff, Jitter, LostPackets.
        """
        raise NotImplementedError

    def run(self) -> float:
        """Run the full algorithm pipeline and return the scenario score."""
        ctx = self.context
        logging.info(f"Simulating {self.name} handover")

        results_folder = self._prepare_results_folder()

        ue_results = self.generate_ue_results()
        self._save_ue_results(ue_results, results_folder)

        gnb_results = self._compute_gnb_results(ue_results, results_folder)

        self._compute_restricted_ue_results(ue_results, gnb_results, results_folder)

        scenario_results = self._aggregate_scenario_results(gnb_results)
        scenario_results.to_csv(os.path.join(results_folder, "scenario.csv"), index=False)

        score = calculate_algorithm_score(scenario_results)
        logging.info(f"Scenario Score: {score}")
        with open(os.path.join(results_folder, "scenario-score.txt"), "w") as file:
            file.write(str(score))

        return score

    def _prepare_results_folder(self) -> str:
        results_folder = os.path.join(self.context.traces_sim_folder, "results", self.name)
        os.makedirs(results_folder, exist_ok=True)
        return results_folder

    def _save_ue_results(self, ue_results: list, results_folder: str) -> None:
        ue_folder = os.path.join(results_folder, "ue-ideal")
        os.makedirs(ue_folder, exist_ok=True)
        for ue, ue_df in enumerate(ue_results):
            pd.DataFrame(ue_df).to_csv(os.path.join(ue_folder, f"UE-{ue}.csv"), index=False)

    def _compute_gnb_results(self, ue_results: list, results_folder: str) -> list:
        ctx = self.context
        gnb_folder = os.path.join(results_folder, "gnb")
        os.makedirs(gnb_folder, exist_ok=True)
        gnb_results = []
        for gnb in range(ctx.nGnbs):
            gnb_df = pd.DataFrame(simulate_gnb(gnb, ctx.intervals, ctx.nUEs, ue_results, ctx.scenario, ctx.packetSize))
            gnb_df.to_csv(os.path.join(gnb_folder, f"GNB-{gnb}.csv"), index=False)
            gnb_results.append(gnb_df)
        return gnb_results

    def _compute_restricted_ue_results(self, ue_results: list, gnb_results: list, results_folder: str) -> list:
        ctx = self.context
        restricted_folder = os.path.join(results_folder, "ue-restricted")
        os.makedirs(restricted_folder, exist_ok=True)
        restricted_results = []
        for ue in range(ctx.nUEs):
            restricted_df = pd.DataFrame(
                simulate_user_restricted(ue_results, gnb_results, ue, ctx.intervals, ctx.packetSize)
            )
            restricted_df.to_csv(os.path.join(restricted_folder, f"UE-{ue}.csv"), index=False)
            restricted_results.append(restricted_df)
        return restricted_results

    def _aggregate_scenario_results(self, gnb_results: list) -> pd.DataFrame:
        ctx = self.context
        scenario_results = []
        for index, interval in enumerate(ctx.intervals):
            interval_data = pd.DataFrame([gnb_df.iloc[index] for gnb_df in gnb_results])
            if len(interval_data) > 0:
                aggregated = interval_data.agg(_SCENARIO_AGGREGATION).to_dict()
            else:
                aggregated = {column: 0 for column in _SCENARIO_AGGREGATION}
            scenario_results.append({"Time": interval, **aggregated})
        return pd.DataFrame(scenario_results)
