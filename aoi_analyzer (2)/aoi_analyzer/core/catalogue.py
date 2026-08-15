"""
Feature catalogue.

A structured record of gaze features drawn from the literature, with two kinds
of content kept deliberately apart:

  how        - the measurement. Arithmetic. Deterministic. We compute it.
  readings   - what papers claim it means. Contested. Attributed, never asserted.

The same feature usually carries SEVERAL readings, and they frequently
disagree: a long fixation is read as deeper processing by one paper and as
search difficulty or confusion by another. That disagreement is the point.
A tool that reported only one reading would be hiding the state of the field.

`status` records whether a feature is computable from the data at hand:

  ready      computable from a single gaze recording
  cohort     needs several participants
  external   needs data from outside the eye tracker (test scores, logs)
  rate       needs a faster tracker than 60 Hz
  absent     needs a channel this export does not contain
"""

from __future__ import annotations

from dataclasses import dataclass, field


PAPERS = {
    "P1": "EyeGASE: An Intelligent Eye Gaze-Based Assessment System for Deeper "
          "Insights into Learner Performance",
    "P2": "Eye Movement and Pupil Measures: A Review",
    "P3": "Fixation duration and the learning process: an eye tracking study "
          "with subtitled videos",
    "P4": "On Task and in Sync: Examining the Relationship between Gaze "
          "Synchrony and Self-reported Attention During Video Lecture Learning",
    "P5": "Predicting Learning by Analyzing Eye-Gaze Data of Reading Behavior",
    "P6": "An Eye Tracking Study of High- and Low-Performing Students in "
          "Solving Interactive and Analytical Problems",
    "P7": "How Do Learners Read the Content in a Multi-source Reading-to-Write "
          "Task? - A Multimodal Study",
    "P8": "Eye-Tracking Data in the Exploration of Students' Engagement with "
          "Representations in Mathematics",
    "P9": "Investigating problem-solving behaviours of university students "
          "through an eye-tracking system using GeoGebra in geometry",
}


@dataclass
class Feature:
    id: str
    name: str
    construct: str
    level: str                 # fixation | aoi | visit | scanpath | episode | session | cohort
    how: str
    readings: list[tuple[str, str]] = field(default_factory=list)
    status: str = "ready"
    needs: str = ""
    aliases: list[str] = field(default_factory=list)

    @property
    def papers(self) -> list[str]:
        return sorted({p for p, _ in self.readings})

    @property
    def contested(self) -> bool:
        """True when papers offer materially different readings."""
        return len({r for _, r in self.readings}) > 1


CATALOGUE: list[Feature] = [

    # ---------------------------------------------------------- fixation ----
    Feature(
        "fix_duration_mean", "Mean fixation duration", "Attention and processing depth",
        "fixation",
        "Arithmetic mean of all fixation durations, in ms.",
        [("P2", "Longer means deeper processing, or greater search difficulty — the "
                "measure alone does not separate the two"),
         ("P3", "Reflects cognitive and affective processing during learning; a "
                "traditional metric, but shown to be insufficient on its own"),
         ("P6", "Indicator of mental effort and depth of processing; longer suggests "
                "reasoning or schema retrieval, shorter suggests rapid or shallow "
                "exploration"),
         ("P8", "Higher values indicate cognitive engagement, or higher difficulty of "
                "the representation"),
         ("P9", "Longer durations imply sustained attention and cognitive processing "
                "of the problem text, linked to better comprehension")],
        aliases=["AFD", "Average Fixation Duration"]),

    Feature(
        "fix_duration_median", "Median fixation duration", "Attention and processing depth",
        "fixation",
        "Middle value of the fixation duration distribution.",
        [("P3", "More robust to the skew of fixation durations than the mean")]),

    Feature(
        "fix_duration_sd", "Fixation duration variability", "Cognitive load",
        "fixation",
        "Standard deviation of fixation durations.",
        [("P2", "Variation in processing difficulty across the task")]),

    Feature(
        "fix_duration_skew", "Skewness of fixation durations", "Distribution shape",
        "fixation",
        "Pearson's coefficient of skewness over the duration distribution.",
        [("P3", "Asymmetry — a long tail indicates rare very long fixations")]),

    Feature(
        "fix_duration_kurtosis", "Kurtosis of fixation durations", "Distribution shape",
        "fixation",
        "Peakedness of the fixation duration distribution.",
        [("P3", "Variability and the presence of extreme values")]),

    Feature(
        "fix_short_66_150", "Short fixations (66-150 ms)", "Categorical fixation bands",
        "fixation",
        "Count and proportion of fixations lasting 66-150 ms.",
        [("P3", "Low attention or distraction — but ambiguous, since expertise also "
                "produces short fixations")]),

    Feature(
        "fix_medium_300_500", "Medium fixations (300-500 ms)", "Categorical fixation bands",
        "fixation",
        "Count and proportion of fixations lasting 300-500 ms.",
        [("P3", "Focused attention, treated as beneficial for learning")]),

    Feature(
        "fix_long_1000", "Very long fixations (over 1000 ms)", "Categorical fixation bands",
        "fixation",
        "Count and proportion of fixations exceeding 1000 ms.",
        [("P3", "Confusion, cognitive overload or boredom — treated as harmful for "
                "learning"),
         ("P6", "Deep processing with minimal switching")]),

    Feature(
        "fix_count_total", "Total fixation count", "Visual search effort",
        "fixation",
        "Number of fixations in the analysis window.",
        [("P2", "More fixations means higher attention, or greater search effort"),
         ("P5", "Overall reading activity; higher counts suggest more visual attention, "
                "or repeated processing of content"),
         ("P9", "Higher counts indicate repeated reading and deeper engagement with "
                "the problem statement")]),

    Feature(
        "fix_rate", "Fixation rate", "Visual search effort",
        "fixation",
        "Fixations per second of retained recording time.",
        [("P2", "Rate of information sampling")]),

    # --------------------------------------------------------------- AOI ----
    Feature(
        "aoi_dwell_time", "Dwell time per AOI", "Attention allocation",
        "aoi",
        "Total time gaze falls inside an AOI, summed across all visits.",
        [("P1", "Longer means deeper processing of that information; indicates "
                "importance, or difficulty"),
         ("P2", "Total attention paid to that area"),
         ("P8", "Total accumulated fixation time; more dwell time suggests more "
                "engagement or processing demand")],
        aliases=["Total fixation duration", "Fixation Duration (AOI-level)"]),

    Feature(
        "aoi_fix_count", "Fixation count per AOI", "Attention allocation",
        "aoi",
        "Number of fixations whose centroid falls inside an AOI.",
        [("P1", "Repeated attention; may indicate difficulty, interest or confusion"),
         ("P2", "Fixations per unit time on that AOI"),
         ("P8", "Higher counts suggest more intensive or repeated processing")]),

    Feature(
        "aoi_dwell_pct", "Percentage dwell per AOI", "Attention allocation",
        "aoi",
        "Each AOI's dwell as a share of total dwell across all AOIs.",
        [("P1", "Proportional allocation of attention, used to infer relative "
                "importance of AOIs in decision-making"),
         ("P8", "How attention is distributed across representations; differences "
                "indicate selective attention strategies")]),

    Feature(
        "aoi_ttff", "Time to first fixation", "Attention capture",
        "aoi",
        "Time from window onset until gaze first enters an AOI.",
        [("P1", "How quickly attention is directed; faster means higher saliency or "
                "relevance"),
         ("P2", "Faster means more efficient attention"),
         ("P9", "Reflects decision-making latency before action; longer times suggest "
                "planning before execution")]),

    Feature(
        "aoi_revisits", "Revisit count", "Re-processing",
        "aoi",
        "Number of times gaze re-enters an AOI after leaving it.",
        [("P2", "Memory refresh, or importance"),
         ("P8", "How often attention returns to a representation"),
         ("P6", "High visit counts indicate frequent shifting of attention, possibly "
                "inefficient or trial-and-error strategies")]),

    Feature(
        "aoi_visit_duration_mean", "Mean visit duration", "Sustained engagement",
        "visit",
        "Mean duration of a single uninterrupted visit to an AOI.",
        [("P6", "Longer visits indicate sustained engagement with a region; shorter "
                "visits with high counts suggest inefficient search")]),

    Feature(
        "aoi_first_fix_duration", "First fixation duration on AOI", "Initial encoding",
        "aoi",
        "Duration of the first fixation landing in an AOI.",
        [("P2", "Initial encoding effort")]),

    Feature(
        "aoi_area_normalised_dwell", "Area-normalised dwell", "Attention allocation",
        "aoi",
        "Dwell time divided by AOI area in pixels.",
        [("P8", "Larger or denser AOIs can artificially inflate fixation counts and "
                "dwell time; normalising attempts to correct for this")]),

    # ---------------------------------------------------------- scanpath ----
    Feature(
        "scanpath_string", "Scanpath string", "Processing order",
        "scanpath",
        "Sequence of AOI labels visited, in order (e.g. Q, A, K, A, B).",
        [("P1", "Captures cognitive processing order and strategy while solving MCQs"),
         ("P4", "Order of visual exploration")]),

    Feature(
        "scanpath_collapsed", "Collapsed scanpath", "Processing order",
        "scanpath",
        "Scanpath with consecutive repetitions removed (QQQKK becomes QK).",
        [("P1", "Highlights transitions between different information units; used for "
                "pattern detection")]),

    Feature(
        "repetitive_aoi_patterns", "Repetitive AOI patterns", "Decision oscillation",
        "scanpath",
        "Repeated substrings of length 2 or more in the scanpath (ACAC, ABAB).",
        [("P1", "Oscillation between options — wavering or indecision")]),

    Feature(
        "transition_matrix", "AOI transition matrix", "Search structure",
        "scanpath",
        "Counts of every AOI-to-AOI transition, as a square matrix.",
        [("P2", "Search structure"),
         ("P6", "Patterns of transitions reveal strategies such as frequent "
                "back-and-forth, or means-end strategy")]),

    Feature(
        "transition_entropy", "Transition entropy", "Search predictability",
        "scanpath",
        "Shannon entropy over the transition distribution.",
        [("P2", "Higher means less predictable gaze; lower means more structured search")]),

    Feature(
        "transition_density", "Transition density", "Switching rate",
        "scanpath",
        "Transitions as a fraction of total fixations.",
        [("P2", "Fraction of gaze events that are transitions"),
         ("P6", "Frequent switching between problem state and operations suggests "
                "iterative comparison, linked to less efficient strategies")]),

    Feature(
        "aoi_switching_rate", "AOI switching rate", "Strategy stability",
        "scanpath",
        "AOI changes per second.",
        [("P6", "Lower switching with fewer transitions indicates well-planned "
                "reasoning and a stable cognitive strategy")]),

    # --------------------------------------------------------- saccades ----
    Feature(
        "saccade_count", "Saccade count", "Search activity",
        "fixation",
        "Number of saccade events.",
        [("P2", "Search activity"),
         ("P4", "Transitions between attention points")]),

    Feature(
        "saccade_amplitude", "Saccade amplitude", "Search scope",
        "fixation",
        "Angular distance between consecutive fixations, in degrees of visual angle, "
        "using the tracker's 3D eye position for true viewing distance.",
        [("P2", "Larger amplitude means broader movement; smaller means a harder task"),
         ("P5", "Larger amplitudes suggest scanning or skipping rather than reading")]),

    Feature(
        "saccade_velocity", "Saccade velocity", "Movement efficiency",
        "fixation",
        "Amplitude divided by saccade duration.",
        [("P2", "Movement efficiency; affected by fatigue and task difficulty")],
        status="rate",
        needs="Reliable velocity needs a faster tracker; at 60 Hz a saccade spans "
              "only one or two samples."),

    Feature(
        "saccade_latency", "Saccade latency", "Response readiness",
        "fixation",
        "Delay from stimulus onset to the first eye movement.",
        [("P2", "Faster means better readiness")],
        status="external",
        needs="Requires a marked stimulus onset."),

    Feature(
        "regression_rate", "Regression rate", "Re-reading",
        "scanpath",
        "Proportion of saccades moving backwards against reading direction.",
        [("P7", "Re-reading, error correction, or deeper comprehension effort"),
         ("P5", "Distinguishes superficial reading from meaningful reading")],
        status="external",
        needs="Requires text-line geometry to define reading direction."),

    # ------------------------------------------------------------- pupil ----
    Feature(
        "pupil_mean", "Mean pupil diameter", "Cognitive load",
        "session",
        "Mean of the tracker's filtered pupil diameter, in mm.",
        [("P2", "Cognitive load or mental effort")],
        needs="Confounded by screen luminance; only comparable when brightness is "
              "held constant across the compared windows."),

    Feature(
        "pupil_change", "Pupil change from baseline", "Cognitive load",
        "session",
        "Mean pupil diameter in a window minus a participant baseline.",
        [("P2", "Change in mental effort relative to rest")],
        needs="Requires a defined baseline period."),

    Feature(
        "pupil_ipa", "Pupil fluctuation indices (ICA, IPA)", "Cognitive workload",
        "session",
        "Wavelet-based indices of rapid pupil fluctuation.",
        [("P2", "Advanced pupil metrics indexing cognitive workload")],
        status="rate",
        needs="These indices are defined for high-rate sampling."),

    # ------------------------------------------------------------ blinks ----
    Feature(
        "blink_rate", "Blink rate", "Fatigue and attention",
        "session",
        "Blinks per minute, detected as runs where both eyes are lost and pupil "
        "readings drop out.",
        [("P2", "Cognitive state, fatigue, attention"),
         ("P1", "Breaks in attention"),
         ("P4", "Interruptions, or noise")],
        needs="Derived from tracking loss rather than a dedicated eyelid channel, so "
              "it will also catch some head movements and off-screen glances."),

    Feature(
        "blink_duration", "Blink duration", "Fatigue",
        "session",
        "Mean length of detected blink events.",
        [("P2", "Longer blinks associate with fatigue and difficulty")]),

    Feature(
        "microsaccade_rate", "Microsaccade rate", "Task difficulty",
        "session",
        "Frequency of small involuntary eye movements.",
        [("P2", "Attention modulation and task difficulty")],
        status="rate",
        needs="Microsaccade detection needs roughly 250 Hz or faster."),

    Feature(
        "smooth_pursuit_gain", "Smooth pursuit gain", "Tracking accuracy",
        "session",
        "Eye velocity divided by target velocity while following a moving object.",
        [("P2", "Tracking accuracy")],
        status="rate",
        needs="Needs a moving target and a faster tracker."),

    Feature(
        "vergence", "Vergence", "Depth perception",
        "session",
        "Difference between the two eyes' gaze positions.",
        [("P2", "Depth perception")],
        needs="Both eyes must be valid simultaneously."),

    # ----------------------------------------------------- decision-level ----
    Feature(
        "response_time", "Response time", "Findability",
        "episode",
        "Time from the start of an episode to the click that ends it.",
        [("P1", "Faster response means easier retrieval or recognition of the correct "
                "answer"),
         ("P6", "Total time to solve each problem; longer times indicate inefficient "
                "strategies")]),

    Feature(
        "dwell_before_commit", "Dwell before commit", "Decision evidence",
        "episode",
        "Dwell on the clicked AOI before the click that selected it.",
        [("P1", "Gaze on the selected option before committing")]),

    Feature(
        "last_aoi_before_click", "Last AOI before click", "Decision evidence",
        "episode",
        "The final AOI fixated before a click.",
        [("P1", "What was being looked at at the moment of decision")]),

    Feature(
        "correct_vs_incorrect_dwell", "Dwell on correct vs distractor options",
        "Decision evidence", "episode",
        "Total fixation duration on the correct option compared with the selected one, "
        "using the Role column of the AOI key.",
        [("P1", "Gaze on the correct answer but a wrong selection is read as low "
                "confidence; confusion between alternatives is read from time spent "
                "on distractors")]),

    Feature(
        "unviewed_options", "Options never fixated", "Decision evidence",
        "episode",
        "Options in the active section that received no fixation before the click.",
        [("P1", "Low attention to a critical option relates to missing information; "
                "linked to incorrect answers or guessing")]),

    Feature(
        "keyword_dwell_pct", "Percentage dwell on keyword", "Inattentional blindness",
        "episode",
        "Share of episode dwell falling on a designated keyword AOI.",
        [("P1", "Fixation on the keyword below about 5% is treated as inattentional "
                "blindness")],
        status="external",
        needs="Requires keyword AOIs to be marked in the AOI key."),

    Feature(
        "whitespace_pct", "Percentage dwell off content", "Engagement",
        "episode",
        "Share of time inside the stimulus but outside every AOI.",
        [("P1", "Higher proportion on question and options means higher task "
                "engagement; time on whitespace is the complement")]),

    Feature(
        "click_revision", "Click revisions", "Decision revision",
        "episode",
        "Consecutive clicks on different options within one episode, with the interval "
        "between them and any gaze in that interval.",
        [("P1", "Oscillation between options — wavering or indecision")]),

    # --------------------------------------------------------- coverage ----
    Feature(
        "tracking_ratio", "Tracking ratio", "Data quality",
        "session",
        "Share of expected samples that are valid.",
        [("P4", "Ensures data quality")]),

    Feature(
        "gaze_entropy", "Entropy of gaze", "Exploration",
        "session",
        "Shannon entropy over the distribution of dwell across AOIs.",
        [("P2", "Higher entropy means exploration; lower means focused control")]),

    Feature(
        "heatmap_density", "Heatmap density", "Attention hotspots",
        "session",
        "Spatial distribution of fixations as a density surface.",
        [("P2", "Saliency and attention hotspots"),
         ("P4", "Where visual attention is concentrated on screen")]),

    # ------------------------------------------------------------ cohort ----
    Feature(
        "gaze_synchrony", "Gaze synchrony", "Shared attention",
        "cohort",
        "Similarity of gaze distribution across participants in the same time window.",
        [("P4", "Higher synchrony means learners attend to the same content, taken to "
                "indicate being on task")],
        status="cohort",
        needs="Several participants viewing the same stimulus on a shared clock."),

    Feature(
        "kld_divergence", "Kullback-Leibler divergence", "Shared attention",
        "cohort",
        "Divergence between two participants' gaze density maps.",
        [("P4", "Lower divergence means more similar gaze patterns, read as higher "
                "attention")],
        status="cohort"),

    Feature(
        "multimatch", "MultiMatch scanpath similarity", "Strategy comparison",
        "cohort",
        "Five-dimensional scanpath comparison: shape, direction, length, position "
        "and duration.",
        [("P4", "Higher similarity means a similar viewing strategy, read as higher "
                "attentional alignment"),
         ("P2", "Comparison of scan paths between participants")],
        status="cohort"),

    Feature(
        "isc", "Inter-subject correlation", "Shared attention",
        "cohort",
        "Correlation of gaze position and pupil diameter across participants, frame "
        "by frame.",
        [("P4", "Real-time synchrony, with high temporal sensitivity")],
        status="cohort"),

    # ---------------------------------------------------------- outcome ----
    Feature(
        "learning_gain", "Learning gain (Hake's gain)", "Learning outcome",
        "session",
        "(Post-test minus pre-test) divided by (maximum minus pre-test).",
        [("P3", "Conceptual improvement")],
        status="external",
        needs="Pre-test and post-test scores."),

    Feature(
        "predicted_knowledge", "Predicted knowledge score", "Knowledge acquisition",
        "session",
        "Output of a regression model trained on gaze features and correctness labels.",
        [("P1", "Higher value means stronger knowledge acquisition")],
        status="external",
        needs="Labelled training data and a fitted model."),

    Feature(
        "self_reported_attention", "Self-reported attention", "Ground truth",
        "session",
        "Experience sampling probes classifying the participant as attentive or not.",
        [("P4", "Used as the reference label for validating gaze-based attention")],
        status="external",
        needs="Probe responses collected during the session."),
]


BY_ID = {f.id: f for f in CATALOGUE}


def by_status(status: str) -> list[Feature]:
    return [f for f in CATALOGUE if f.status == status]


def by_construct() -> dict[str, list[Feature]]:
    out: dict[str, list[Feature]] = {}
    for f in CATALOGUE:
        out.setdefault(f.construct, []).append(f)
    return out


def contested() -> list[Feature]:
    """Features on which the papers do not agree."""
    return [f for f in CATALOGUE if f.contested]


def summary() -> dict:
    counts: dict[str, int] = {}
    for f in CATALOGUE:
        counts[f.status] = counts.get(f.status, 0) + 1
    return {
        "features": len(CATALOGUE),
        "papers": len(PAPERS),
        "by_status": counts,
        "contested": len(contested()),
        "constructs": len(by_construct()),
    }
