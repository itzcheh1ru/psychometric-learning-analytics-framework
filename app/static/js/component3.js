/**
 * component3.js – Client-side logic for Component 3:
 * Longitudinal AI-Assisted Study Pattern Analytics prototype.
 *
 * Responsibilities:
 *   - Client-side validation for weekly study record inputs
 *   - Validate weekly records through /api/component3/validate-weekly-record
 *   - Save validated user check-ins in browser-local storage
 *   - Render participant-specific charts separately from imported-dataset charts
 *   - Form reset
 *   - Load Component 3 analytical summary
 *   - Load AI-assisted vs independent study-share chart
 *   - Load weekly prompt-frequency chart
 *   - Load study-pattern shift chart
 *
 * CRITICAL RESEARCH INTEGRITY:
 *   - Imported-dataset analytical values are obtained from backend APIs
 *   - Browser-local user charts are descriptive previews, not research findings
 *   - User-entered records are never sent to or merged with the imported dataset
 */

"use strict";

(function () {

    /* ============================================================
       PART 1 — WEEKLY RECORD VALIDATION
       ============================================================ */

    var VALIDATE_URL = "/api/component3/validate-weekly-record";
    var USER_ANALYSIS_URL = "/api/component3/student/analyze";
    var PRELIMINARY_STATUS_URL = "/api/component3/preliminary/status";
    var USER_RECORDS_KEY = "component3.userWeeklyRecords.v1";
    var RECOMMENDATION_TRACKING_KEY =
        "component3.recommendationTracking.v1";
    var activeUserParticipant = null;
    var userCharts = [];
    var instructorCharts = [];


    var REQUIRED_FIELDS = [
        {
            id: "participant_reference",
            label: "Private user code",
            errorId: "ref_error"
        },
        {
            id: "study_week",
            label: "Study Week",
            errorId: "week_error"
        },
        {
            id: "ai_study_hours",
            label: "AI-assisted study hours",
            errorId: "ai_hours_error"
        },
        {
            id: "independent_study_hours",
            label: "Independent study hours",
            errorId: "ind_hours_error"
        },
        {
            id: "learning_activity",
            label: "Main learning activity",
            errorId: "activity_error"
        },
        {
            id: "prompt_count",
            label: "Academic prompts this week",
            errorId: "prompt_count_error"
        },
        {
            id: "prompt_purpose",
            label: "Primary Prompt Purpose",
            errorId: "purpose_error"
        }
    ];


    var FIELD_LABELS = {

        participant_reference:
            "Private user code",

        study_week:
            "Study Week",

        ai_study_hours:
            "AI-assisted study hours",

        independent_study_hours:
            "Independent study hours",

        learning_activity:
            "Main learning activity",

        prompt_count:
            "Academic prompts this week",

        prompt_purpose:
            "Primary Prompt Purpose",

        study_methods:
            "Study Methods",

        perceived_productivity:
            "Perceived Productivity",

        workload_pressure:
            "Workload / Deadline Pressure",

        prompt_detail:
            "Self-Reported Prompt Detail Rating",

        ai_sessions:
            "AI-supported study sessions",

        other_prompt_purposes:
            "Other prompt purposes",

        follow_up_prompt_behaviour:
            "Follow-up prompt behaviour"

    };


    /* ============================================================
       PART 2 — EXISTING WEEKLY RECORD FORM ELEMENTS
       ============================================================ */

    var form =
        document.getElementById("weeklyRecordForm");

    var submitBtn =
        document.getElementById("validateWeeklyBtn");

    var resetBtn =
        document.getElementById("resetWeeklyBtn");

    var previewSection =
        document.getElementById(
            "validationPreviewSection"
        );

    var successBlock =
        document.getElementById(
            "validationSuccessBlock"
        );

    var errorBlock =
        document.getElementById(
            "validationErrorBlock"
        );

    var summaryBody =
        document.getElementById(
            "weeklyRecordSummaryBody"
        );

    var errorList =
        document.getElementById(
            "weeklyErrorList"
        );

    var userDataSection =
        document.querySelector(".c3-user-data");

    var userDataStatus =
        document.getElementById("userDataStatus");

    var userCurrentPattern =
        document.getElementById("userCurrentPattern");

    var userKeyInsight =
        document.getElementById("userKeyInsight");

    var preliminaryModelStatus =
        document.getElementById("preliminaryModelStatus");

    var userRecommendations =
        document.getElementById("userRecommendations");

    var recommendationUsefulnessSummary =
        document.getElementById("recommendationUsefulnessSummary");

    var recommendationBehaviorSummary =
        document.getElementById("recommendationBehaviorSummary");

    var nextWeekCheckinButton =
        document.getElementById("nextWeekCheckinButton");

    var userParticipantCharts =
        document.getElementById("userParticipantCharts");

    var studentProfileCodeInput =
        document.getElementById("studentProfileCode");

    var loadSavedProfileButton =
        document.getElementById("loadSavedProfileButton");

    var clearUserDataBtn =
        document.getElementById("clearUserDataBtn");

    var studentPatternTransitions =
        document.getElementById("studentPatternTransitions");

    var studentChangeSummary =
        document.getElementById("studentChangeSummary");

    var studentLimitationsContent =
        document.getElementById("studentLimitationsContent");

    var studentGoal =
        document.getElementById("studentGoal");

    var studentGoalSelect =
        document.getElementById("studentGoalSelect");

    var studentGoalStatus =
        document.getElementById("studentGoalStatus");

    var selectedStudentWeek = null;
    var activeCheckinStep = 1;

    var CHECKIN_STEP_FIELDS = {
        1: ["participant_reference", "study_week"],
        2: ["ai_study_hours", "independent_study_hours"],
        3: ["learning_activity"],
        4: ["prompt_count", "prompt_purpose", "ai_sessions"],
        5: null
    };


    function readUserRecords() {

        var stored =
            window.localStorage.getItem(USER_RECORDS_KEY);

        if (stored === null) {
            return [];
        }

        var records =
            JSON.parse(stored);

        if (
            !Array.isArray(records) ||
            records.some(function (record) {
                return !record ||
                    typeof record !== "object" ||
                    typeof record.participant_reference !== "string" ||
                    typeof record.study_week !== "string";
            })
        ) {
            throw new Error("Saved browser data has an invalid format.");
        }

        return records;

    }


    function weekNumber(record) {

        var match =
            String(record.study_week || "").match(/\d+/);

        return match ? Number(match[0]) : 0;

    }

    function weekLabel(value) {
        var number = weekNumber({study_week: value});
        return number
            ? "Week " + String(number).padStart(2, "0")
            : String(value || "");
    }

    function readRecommendationTracking() {
        var stored =
            window.localStorage.getItem(RECOMMENDATION_TRACKING_KEY);
        if (stored === null) {
            return [];
        }
        var tracking = JSON.parse(stored);
        if (
            !Array.isArray(tracking) ||
            tracking.some(function (event) {
                return !event ||
                    typeof event !== "object" ||
                    typeof event.tracking_event_id !== "string" ||
                    typeof event.user_code !== "string" ||
                    !event.recommendation_shown ||
                    typeof event.recommendation_shown !== "object";
            })
        ) {
            throw new Error("Saved recommendation tracking has an invalid format.");
        }
        return tracking;
    }


    function writeRecommendationTracking(tracking) {
        window.localStorage.setItem(
            RECOMMENDATION_TRACKING_KEY,
            JSON.stringify(tracking)
        );
    }


    function recordShownRecommendations(userCode, latest, recommendations) {
        var tracking = readRecommendationTracking();
        var shownAt = new Date();
        var localDate = [
            shownAt.getFullYear(),
            String(shownAt.getMonth() + 1).padStart(2, "0"),
            String(shownAt.getDate()).padStart(2, "0")
        ].join("-");
        var shownWeek = latest.study_week;
        var indicators = {
            ai_study_share: latest.ai_study_share,
            independent_study_share: latest.independent_study_share,
            ai_study_hours: latest.ai_study_hours,
            independent_study_hours: latest.independent_study_hours,
            prompt_frequency: latest.prompt_frequency,
            prompt_detail: latest.prompt_detail,
            workload_pressure: latest.workload_pressure
        };
        recommendations.forEach(function (recommendation) {
            var trackingId = [
                userCode,
                shownWeek,
                recommendation.recommendation_id
            ].join("|");
            if (tracking.some(function (event) {
                return event.tracking_event_id === trackingId;
            })) {
                return;
            }
            tracking.push({
                tracking_event_id: trackingId,
                recommendation_id: recommendation.recommendation_id,
                user_code: userCode,
                shown_date: localDate,
                shown_at: shownAt.toISOString(),
                shown_week: shownWeek,
                trigger_indicators: indicators,
                recommendation_shown: {
                    category: recommendation.category ||
                        recommendation.recommendation_id,
                    text: recommendation.recommendation ||
                        recommendation.action ||
                        recommendation.recommendation_text ||
                        recommendation.guidance,
                    trigger_condition: recommendation.trigger_condition ||
                        recommendation.why ||
                        recommendation.why_this_was_suggested,
                    reason: recommendation.why ||
                        recommendation.why_this_was_suggested ||
                        recommendation.reason,
                    source_id: recommendation.source_id ||
                        recommendation.recommendation_id,
                    priority: recommendation.priority,
                    applicable_user_pattern:
                        recommendation.applicable_user_pattern
                },
                first_suggested_week: weekLabel(shownWeek),
                last_suggested_week: weekLabel(shownWeek),
                remains_relevant:
                    recommendation.remains_relevant !== false,
                recommendation_status:
                    recommendation.recommendation_status ||
                    "currently_relevant",
                supporting_behaviour_changed:
                    recommendation.supporting_behaviour_changed === true,
                helpfulness_rating: null,
                optional_feedback: "",
                action_status: null,
                follow_up: null
            });
        });
        tracking.forEach(function (event) {
            if (event.user_code !== userCode) {
                return;
            }
            var sameRecommendation = tracking.filter(function (candidate) {
                return candidate.user_code === userCode &&
                    candidate.recommendation_id === event.recommendation_id;
            });
            var shownWeeks = sameRecommendation.map(function (candidate) {
                return weekNumber({study_week: candidate.shown_week});
            }).filter(function (week) {
                return week > 0;
            });
            if (shownWeeks.length) {
                event.first_suggested_week =
                    weekLabel(Math.min.apply(Math, shownWeeks));
                event.last_suggested_week =
                    weekLabel(Math.max.apply(Math, shownWeeks));
            }
        });
        writeRecommendationTracking(tracking);
        return tracking;
    }


    function indicatorValue(record, key) {
        var total = Number(record.ai_study_hours) +
            Number(record.independent_study_hours);
        if (key === "ai_study_share") {
            return total > 0
                ? Number(record.ai_study_hours) / total * 100
                : null;
        }
        if (key === "independent_study_share") {
            return total > 0
                ? Number(record.independent_study_hours) / total * 100
                : null;
        }
        if (key === "prompt_frequency") {
            return Number(record.prompt_count);
        }
        if (key === "prompt_detail") {
            return record.prompt_detail === null ||
                record.prompt_detail === undefined ||
                record.prompt_detail === ""
                ? null
                : Number(record.prompt_detail);
        }
        if (key === "workload_pressure") {
            return record.workload_pressure || null;
        }
        return null;
    }


    function followUpIndicators(event) {
        var category = event.recommendation_shown.category;
        if (category === "high_prompt_frequency") {
            return ["prompt_frequency"];
        }
        if (category === "very_low_prompt_detail") {
            return ["prompt_detail"];
        }
        if (category === "increasing_independent_study") {
            return ["independent_study_share"];
        }
        if (category === "stable_balanced_study_behaviour") {
            return ["ai_study_share", "independent_study_share"];
        }
        return ["ai_study_share"];
    }


    function describeIndicatorChange(key, before, after, week) {
        if (
            typeof before !== "number" ||
            typeof after !== "number" ||
            !Number.isFinite(before) ||
            !Number.isFinite(after)
        ) {
            return null;
        }
        var delta = after - before;
        var direction = delta > 0
            ? "increased"
            : delta < 0
                ? "decreased"
                : "was unchanged";
        var label = key === "prompt_frequency"
            ? "Prompt frequency"
            : key === "prompt_detail"
                ? "Prompt detail rating"
                : key === "independent_study_share"
                    ? "Independent Study Share"
                    : "AI-assisted study share";
        var magnitude = Math.abs(delta).toFixed(1);
        var unit = key.indexOf("_share") !== -1
            ? " percentage points"
            : key === "prompt_frequency"
                ? " prompts"
                : " rating points";
        return label + " " + direction + " by " + magnitude + unit +
            " in " + week + " after the previous observation.";
    }


    function reconcileRecommendationFollowUps(userRecords, tracking) {
        var changed = false;
        tracking.forEach(function (event) {
            var followUpRecord = userRecords
                .filter(function (record) {
                    return String(record.participant_reference) ===
                            event.user_code &&
                        weekNumber(record) > weekNumber({
                            study_week: event.shown_week
                        });
                })
                .sort(function (left, right) {
                    return weekNumber(left) - weekNumber(right);
                })[0];
            if (!followUpRecord) {
                return;
            }
            var keys = followUpIndicators(event);
            var changes = keys.map(function (key) {
                var before = event.trigger_indicators[key];
                var after = indicatorValue(followUpRecord, key);
                return describeIndicatorChange(
                    key,
                    before,
                    after,
                    followUpRecord.study_week
                );
            }).filter(Boolean);
            var followUp = {
                week: followUpRecord.study_week,
                measures: keys.reduce(function (result, key) {
                    result[key] = indicatorValue(followUpRecord, key);
                    return result;
                }, {}),
                observed_changes: changes
            };
            if (JSON.stringify(event.follow_up) !== JSON.stringify(followUp)) {
                event.follow_up = followUp;
                changed = true;
            }
        });
        if (changed) {
            writeRecommendationTracking(tracking);
        }
        return tracking;
    }


    function renderRecommendationTrackingSummary(tracking) {
        if (
            !recommendationUsefulnessSummary ||
            !recommendationBehaviorSummary
        ) {
            return;
        }
        recommendationUsefulnessSummary.replaceChildren();
        recommendationBehaviorSummary.replaceChildren();
        var rated = tracking.filter(function (event) {
            return event.helpfulness_rating !== null &&
                event.helpfulness_rating !== undefined;
        }).length;
        var ratedHelpful = tracking.filter(function (event) {
            return Number(event.helpfulness_rating) >= 4;
        }).length;
        var observed = tracking.filter(function (event) {
            return event.follow_up &&
                event.follow_up.observed_changes.length > 0;
        });
        var awaitingFollowUp = tracking.filter(function (event) {
            return !event.follow_up;
        }).length;
        var noComparableMeasures = tracking.filter(function (event) {
            return event.follow_up &&
                event.follow_up.observed_changes.length === 0;
        }).length;
        [
            ["Suggestions shown", tracking.length],
            ["Feedback shared", rated],
            ["Marked helpful", ratedHelpful]
        ].forEach(function (item) {
            var card = document.createElement("div");
            card.className = "c3-user-analysis__metric";
            appendText(card, "dt", "", item[0]);
            appendText(card, "dd", "", String(item[1]));
            recommendationUsefulnessSummary.appendChild(card);
        });
        [
            ["A change noticed later", observed.length],
            ["Check-in still to come", awaitingFollowUp],
            ["No comparable measure", noComparableMeasures]
        ].forEach(function (item) {
            var card = document.createElement("div");
            card.className = "c3-user-analysis__metric";
            appendText(card, "dt", "", item[0]);
            appendText(card, "dd", "", String(item[1]));
            recommendationBehaviorSummary.appendChild(card);
        });
        var changes = document.createElement("ul");
        changes.className = "c3-recommendation-tracking__changes";
        observed.forEach(function (event) {
            event.follow_up.observed_changes.forEach(function (change) {
                var item = document.createElement("li");
                item.textContent = change;
                changes.appendChild(item);
            });
        });
        if (changes.childElementCount) {
            recommendationBehaviorSummary.appendChild(changes);
        } else {
            appendText(
                recommendationBehaviorSummary,
                "p",
                "c3-data-note",
                "No comparable change is available yet. These observations are descriptive, not evidence that a suggestion caused a change."
            );
        }
        appendText(
            recommendationBehaviorSummary,
            "p",
            "c3-data-note",
            "Observed changes are descriptive only; they do not show that a suggestion caused a change."
        );
    }


    function saveRecommendationFeedback(
        trackingId,
        rating,
        feedback,
        actionStatus
    ) {
        if (
            rating !== null &&
            (!Number.isInteger(rating) || rating < 1 || rating > 5)
        ) {
            throw new Error("Helpfulness rating must be an integer from 1 to 5.");
        }
        if (typeof feedback !== "string" || feedback.length > 500) {
            throw new Error("Feedback must be text no longer than 500 characters.");
        }
        if (
            actionStatus !== null &&
            ["Tried it", "Not yet", "Not relevant"].indexOf(actionStatus) === -1
        ) {
            throw new Error("Choose an offered recommendation status.");
        }
        var tracking = readRecommendationTracking();
        var event = tracking.find(function (item) {
            return item.tracking_event_id === trackingId;
        });
        if (!event) {
            throw new Error("The shown recommendation was not found.");
        }
        event.helpfulness_rating = rating;
        event.optional_feedback = feedback;
        event.action_status = actionStatus;
        writeRecommendationTracking(tracking);
        renderRecommendationTrackingSummary(tracking);
    }


    function destroyUserCharts() {

        userCharts.forEach(function (chart) {
            chart.destroy();
        });

        userCharts = [];

    }


    function resizeChartsWithin(container) {
        if (
            !container ||
            !window.Chart ||
            typeof window.Chart.getChart !== "function"
        ) {
            return;
        }
        container.querySelectorAll("canvas").forEach(function (canvas) {
            var chart = window.Chart.getChart(canvas);
            if (chart) {
                chart.resize();
            }
        });
    }


    function renderUserSvgChart(definition, canvas, records) {
        var namespace = "http://www.w3.org/2000/svg";
        var svg = document.createElementNS(namespace, "svg");
        svg.setAttribute("viewBox", "0 0 600 240");
        svg.setAttribute("role", "img");
        svg.setAttribute("aria-label", definition.title);
        svg.classList.add("c3-user-svg-chart");

        var title = document.createElementNS(namespace, "title");
        title.textContent = definition.title;
        svg.appendChild(title);

        var values = definition.datasets.reduce(function (all, dataset) {
            return all.concat(dataset.values.filter(function (value) {
                return value !== null &&
                    value !== undefined &&
                    Number.isFinite(Number(value));
            }).map(Number));
        }, []);
        var min = 0;
        var max = definition.axisMax ||
            Math.max(
                1,
                Math.ceil(values.length ? Math.max.apply(null, values) : 1)
            );
        var left = 44;
        var right = 584;
        var top = 18;
        var bottom = 188;
        var pointX = function (index) {
            return records.length === 1
                ? (left + right) / 2
                : left + index * (right - left) / (records.length - 1);
        };
        var pointY = function (value) {
            return bottom - (Number(value) - min) / (max - min || 1) *
                (bottom - top);
        };

        [0, 0.5, 1].forEach(function (fraction) {
            var y = bottom - fraction * (bottom - top);
            var gridLine = document.createElementNS(namespace, "line");
            gridLine.setAttribute("x1", left);
            gridLine.setAttribute("x2", right);
            gridLine.setAttribute("y1", y);
            gridLine.setAttribute("y2", y);
            gridLine.setAttribute("class", "c3-user-svg-chart__grid");
            svg.appendChild(gridLine);

            var tick = document.createElementNS(namespace, "text");
            tick.setAttribute("x", left - 8);
            tick.setAttribute("y", y + 4);
            tick.setAttribute("text-anchor", "end");
            tick.textContent = String(Math.round(min + fraction * (max - min)));
            svg.appendChild(tick);
        });

        definition.datasets.forEach(function (dataset, datasetIndex) {
            if (definition.type === "bar") {
                dataset.values.forEach(function (value, index) {
                    if (
                        value === null ||
                        value === undefined ||
                        !Number.isFinite(Number(value))
                    ) {
                        return;
                    }
                    var width = Math.min(
                        24,
                        (right - left) / Math.max(records.length, 1) /
                            definition.datasets.length * 0.55
                    );
                    var offset =
                        (datasetIndex - (definition.datasets.length - 1) / 2) *
                        (width + 4);
                    var rect = document.createElementNS(namespace, "rect");
                    rect.setAttribute("x", pointX(index) + offset - width / 2);
                    rect.setAttribute("y", pointY(value));
                    rect.setAttribute("width", width);
                    rect.setAttribute("height", Math.max(0, bottom - pointY(value)));
                    rect.setAttribute("fill", dataset.color);
                    rect.setAttribute("rx", 3);
                    svg.appendChild(rect);
                });
            } else {
                var pathData = "";
                var drawing = false;
                dataset.values.forEach(function (value, index) {
                    if (
                        value === null ||
                        value === undefined ||
                        !Number.isFinite(Number(value))
                    ) {
                        drawing = false;
                        return;
                    }
                    pathData +=
                        (drawing ? " L " : " M ") +
                        pointX(index) +
                        " " +
                        pointY(value);
                    drawing = true;
                });
                var path = document.createElementNS(namespace, "path");
                path.setAttribute("d", pathData);
                path.setAttribute("fill", "none");
                path.setAttribute("stroke", dataset.color);
                path.setAttribute("stroke-width", 3);
                svg.appendChild(path);
                dataset.values.forEach(function (value, index) {
                    if (
                        value === null ||
                        value === undefined ||
                        !Number.isFinite(Number(value))
                    ) {
                        return;
                    }
                    var point = document.createElementNS(namespace, "circle");
                    point.setAttribute("cx", pointX(index));
                    point.setAttribute("cy", pointY(value));
                    point.setAttribute("r", 4);
                    point.setAttribute("fill", dataset.color);
                    svg.appendChild(point);
                });
            }
        });

        records.forEach(function (record, index) {
            var label = document.createElementNS(namespace, "text");
            label.setAttribute("x", pointX(index));
            label.setAttribute("y", 212);
            label.setAttribute("text-anchor", "middle");
            label.textContent = String(record.study_week).replace("Week ", "W");
            svg.appendChild(label);
        });

        var chartWrap = canvas.parentElement;
        canvas.replaceWith(svg);
        var legend = document.createElement("div");
        legend.className = "c3-user-svg-chart__legend";
        definition.datasets.forEach(function (dataset) {
            var key = document.createElement("span");
            key.textContent = dataset.label;
            key.style.setProperty("--chart-color", dataset.color);
            legend.appendChild(key);
        });
        chartWrap.appendChild(legend);
    }


    function formatUserMetric(value, suffix) {
        if (value === null || value === undefined || !Number.isFinite(Number(value))) {
            return "Not available";
        }
        return Number(value).toFixed(1) + (suffix || "");
    }


    function appendText(parent, tagName, className, text) {
        var element = document.createElement(tagName);
        if (className) {
            element.className = className;
        }
        element.textContent = text;
        parent.appendChild(element);
        return element;
    }


    function clearAndAppend(parent, tagName, className, text) {
        if (!parent) {
            return null;
        }
        parent.replaceChildren();
        return appendText(parent, tagName, className, text);
    }


    function formatStudentValue(field, value) {
        if (value === null || value === undefined || value === "") {
            return "Not reported";
        }
        if (Array.isArray(value)) {
            return value.length ? value.join(", ") : "Not reported";
        }
        if (typeof value === "number") {
            var unit = {
                ai_study_hours: " hours",
                independent_study_hours: " hours",
                total_study_hours: " hours",
                ai_study_share: "%",
                independent_study_share: "%",
                ai_sessions: " sessions",
                prompt_frequency: " prompts",
                prompt_detail: " / 5"
            }[field] || "";
            return formatUserMetric(value, unit);
        }
        return String(value);
    }


    function studentFieldLabel(field) {
        return {
            ai_study_hours: "AI-assisted study",
            independent_study_hours: "Independent study",
            total_study_hours: "Total study time",
            ai_study_share: "AI Study Share",
            independent_study_share: "Independent Study Share",
            ai_sessions: "AI-supported study sessions",
            prompt_frequency: "Prompt Frequency",
            workload_pressure: "Workload / Academic Pressure",
            perceived_productivity: "Perceived Productivity",
            learning_activity: "Learning Activity",
            study_methods: "Study Methods",
            prompt_purpose: "Prompt Purpose",
            prompt_detail: "Prompt Detail",
            follow_up_prompt_behaviour: "Follow-up Prompt Behaviour"
        }[field] || String(field || "").replace(/_/g, " ");
    }


    function renderStudentJourneySummary(analysis) {
        if (!userCurrentPattern) {
            return;
        }
        userCurrentPattern.replaceChildren();
        var coverage = analysis.data_coverage || {};
        var pattern = analysis.observed_pattern || {};
        var timeline = Array.isArray(analysis.timeline)
            ? analysis.timeline
            : [];
        var latest = timeline.slice().reverse().find(function (week) {
            return week.observed;
        });
        var overview = document.createElement("div");
        overview.className = "c3-student-overview";

        var current = document.createElement("article");
        current.className = "c3-student-overview__primary";
        appendText(current, "span", "c3-student-overview__label", "CURRENT OBSERVED PATTERN");
        appendText(
            current,
            "strong",
            "",
            pattern.current_pattern || "Insufficient Evidence"
        );
        appendText(
            current,
            "span",
            "c3-student-overview__meta",
            (pattern.current_pattern_week || "Latest observed week unavailable") +
                " · " +
                (pattern.evidence_level || "Insufficient Evidence")
        );
        overview.appendChild(current);

        var stats = document.createElement("div");
        stats.className = "c3-student-overview__stats";
        [
            [
                "Overall six-week pattern",
                pattern.overall_six_week_pattern || "Insufficient Evidence"
            ],
            [
                "Observed weeks",
                String(coverage.number_of_observations || 0) + " of 6"
            ],
            [
                "Trajectory",
                coverage.trajectory_complete
                    ? "Complete"
                    : "Incomplete"
            ],
            [
                "Latest observed week",
                latest ? latest.week_label : "Not available"
            ]
        ].forEach(function (item) {
            var card = document.createElement("div");
            appendText(card, "span", "", item[0]);
            appendText(card, "strong", "", item[1]);
            stats.appendChild(card);
        });
        overview.appendChild(stats);

        var note = document.createElement("p");
        note.className = "c3-data-note";
        var missing = coverage.missing_weeks || [];
        note.textContent = missing.length
            ? "Missing weeks: " + missing.join(", ") +
                ". These weeks remain unobserved."
            : "All six study weeks are represented in the available observations.";
        overview.appendChild(note);
        userCurrentPattern.appendChild(overview);
    }


    function renderStudentTrendSummary(analysis) {
        if (!studentChangeSummary) {
            return;
        }
        studentChangeSummary.replaceChildren();
        var summary = analysis.study_summary || {};
        var prompt = summary.prompt_behaviour || {};
        var metrics = [
            {
                field: "ai_study_share",
                label: "AI Study Share",
                unit: " percentage points",
                summary: summary.ai_assisted_study
            },
            {
                field: "independent_study_share",
                label: "Independent Study Share",
                unit: " percentage points",
                summary: summary.independent_study
            },
            {
                field: "total_study_hours",
                label: "Total study time",
                unit: " hours",
                summary: summary.total_study_time
            },
            {
                field: "prompt_frequency",
                label: "Prompt Frequency",
                unit: " prompts",
                summary: prompt.frequency
            }
        ];
        var grid = document.createElement("div");
        grid.className = "c3-student-change-grid";
        metrics.forEach(function (metric) {
            var item = metric.summary;
            if (!item) {
                return;
            }
            var card = document.createElement("article");
            card.className = "c3-student-change-card";
            appendText(card, "h4", "", metric.label);
            var first = item.first_observed || {};
            var latest = item.latest_observed || {};
            appendText(
                card,
                "p",
                "",
                "First: " + formatStudentValue(metric.field, first.value) +
                    (first.week ? " (" + first.week + ")" : "")
            );
            appendText(
                card,
                "p",
                "",
                "Latest: " + formatStudentValue(metric.field, latest.value) +
                    (latest.week ? " (" + latest.week + ")" : "")
            );
            var change = item.first_to_latest_change;
            appendText(
                card,
                "p",
                "c3-student-change-card__change",
                "First-to-latest change: " +
                    (change === null || change === undefined
                        ? "Not available"
                        : formatUserMetric(change, metric.unit))
            );
            var trend = item.trend || {};
            var trendText = trend.status === "calculated"
                ? (trend.direction || "Trend calculated")
                : "Trend not calculated";
            if (
                trend.status === "calculated" &&
                trend.slope_per_week !== null &&
                trend.slope_per_week !== undefined
            ) {
                trendText += " · slope " +
                    formatUserMetric(trend.slope_per_week, metric.unit + " per week");
            }
            appendText(card, "small", "", trendText);
            var detailParts = [];
            if (item.mean !== null && item.mean !== undefined) {
                detailParts.push(
                    "Mean " + formatStudentValue(metric.field, item.mean)
                );
            }
            if (
                item.minimum !== null &&
                item.minimum !== undefined &&
                item.maximum !== null &&
                item.maximum !== undefined
            ) {
                detailParts.push(
                    "Range " +
                        formatStudentValue(metric.field, item.minimum) +
                        " to " +
                        formatStudentValue(metric.field, item.maximum)
                );
            }
            if (
                item.variability_standard_deviation !== null &&
                item.variability_standard_deviation !== undefined
            ) {
                detailParts.push(
                    "Variability (SD) " +
                        formatStudentValue(
                            metric.field,
                            item.variability_standard_deviation
                        )
                );
            }
            detailParts.push(
                item.valid_observation_count +
                    " valid observation(s)"
            );
            appendText(card, "small", "", detailParts.join(" · "));
            grid.appendChild(card);
        });
        studentChangeSummary.appendChild(grid);

        var categories = [
            ["Workload", summary.workload],
            ["Perceived productivity", summary.productivity],
            [
                "Learning activity",
                summary.learning_activity
            ],
            [
                "Study methods",
                summary.study_methods
            ],
            [
                "Prompt purpose",
                prompt.purpose
            ],
            [
                "Prompt detail",
                prompt.detail
            ]
        ];
        var categoryList = document.createElement("ul");
        categoryList.className = "c3-student-category-changes";
        categories.forEach(function (item) {
            var categorical = item[1];
            if (!categorical) {
                return;
            }
            var first = categorical.first_observed || {};
            var latest = categorical.latest_observed || {};
            var description = item[0] + ": " +
                formatStudentValue(
                    item[0],
                    first.category !== undefined
                        ? first.category
                        : first.value
                ) +
                (first.week ? " (" + first.week + ")" : "") +
                " → " +
                formatStudentValue(
                    item[0],
                    latest.category !== undefined
                        ? latest.category
                        : latest.value
                ) +
                (latest.week ? " (" + latest.week + ")" : "");
            appendText(categoryList, "li", "", description);
        });
        if (categoryList.childElementCount) {
            appendText(
                studentChangeSummary,
                "h4",
                "c3-student-category-changes__heading",
                "Context indicators"
            );
            studentChangeSummary.appendChild(categoryList);
        }
    }


    function renderStudentChart(container, title, labels, datasets, maximum) {
        var card = document.createElement("section");
        card.className = "c3-student-chart-card";
        appendText(card, "h4", "", title);
        var canvas = document.createElement("canvas");
        canvas.setAttribute("role", "img");
        canvas.setAttribute("aria-label", title + " across observed study weeks");
        card.appendChild(canvas);

        if (typeof Chart === "function") {
            var chart = new Chart(canvas, {
                type: "line",
                data: {
                    labels: labels,
                    datasets: datasets.map(function (dataset) {
                        return {
                            label: dataset.label,
                            data: dataset.values,
                            borderColor: dataset.color,
                            backgroundColor: dataset.color,
                            pointRadius: 4,
                            borderWidth: 2,
                            tension: 0.2,
                            spanGaps: false,
                            fill: false
                        };
                    })
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        legend: {position: "bottom"}
                    },
                    scales: {
                        x: {
                            grid: {display: false},
                            title: {display: true, text: "Study week"}
                        },
                        y: {
                            beginAtZero: true,
                            max: maximum,
                            title: {display: true, text: datasets[0].axisTitle}
                        }
                    }
                }
            });
            userCharts.push(chart);
        } else {
            appendText(
                card,
                "p",
                "c3-data-note",
                "The chart library is unavailable; exact observed values are listed below."
            );
        }

        var details = document.createElement("details");
        details.className = "c3-student-chart-values";
        appendText(details, "summary", "", "View exact observed values");
        var table = document.createElement("table");
        var header = document.createElement("tr");
        appendText(header, "th", "", "Week");
        datasets.forEach(function (dataset) {
            appendText(header, "th", "", dataset.label);
        });
        var thead = document.createElement("thead");
        thead.appendChild(header);
        table.appendChild(thead);
        var body = document.createElement("tbody");
        labels.forEach(function (label, index) {
            var row = document.createElement("tr");
            appendText(row, "th", "", label);
            datasets.forEach(function (dataset) {
                var cell = document.createElement("td");
                cell.textContent = formatStudentValue(
                    dataset.field,
                    dataset.values[index]
                );
                row.appendChild(cell);
            });
            body.appendChild(row);
        });
        table.appendChild(body);
        details.appendChild(table);
        card.appendChild(details);
        container.appendChild(card);
    }


    function renderStudentSelectedWeek(container, week) {
        container.replaceChildren();
        var heading = document.createElement("h4");
        heading.textContent = week.week_label;
        container.appendChild(heading);
        if (!week.observed || !week.values) {
            appendText(
                container,
                "p",
                "",
                "No observation was recorded for this week. No values have been filled in."
            );
            return;
        }
        var definitions = [
            ["ai_study_hours", "AI-assisted study"],
            ["independent_study_hours", "Independent study"],
            ["total_study_hours", "Total study time"],
            ["ai_study_share", "AI Study Share"],
            ["independent_study_share", "Independent Study Share"],
            ["prompt_frequency", "Prompt Frequency"],
            ["workload_pressure", "Workload / Academic Pressure"],
            ["perceived_productivity", "Perceived Productivity"],
            ["learning_activity", "Learning Activity"],
            ["study_methods", "Study Methods"],
            ["prompt_purpose", "Prompt Purpose"],
            ["prompt_detail", "Prompt Detail"],
            ["follow_up_prompt_behaviour", "Follow-up Prompt Behaviour"]
        ];
        var list = document.createElement("dl");
        list.className = "c3-student-week-values";
        definitions.forEach(function (item) {
            var term = document.createElement("dt");
            term.textContent = item[1];
            var value = document.createElement("dd");
            value.textContent = formatStudentValue(
                item[0],
                week.values[item[0]]
            );
            list.appendChild(term);
            list.appendChild(value);
        });
        container.appendChild(list);
    }


    function renderStudentTimeline(analysis) {
        if (!userParticipantCharts) {
            return;
        }
        destroyUserCharts();
        userParticipantCharts.replaceChildren();
        var timeline = Array.isArray(analysis.timeline)
            ? analysis.timeline
            : [];
        if (!timeline.length) {
            appendText(
                userParticipantCharts,
                "p",
                "c3-user-data__empty",
                "No weekly timeline is available."
            );
            return;
        }

        var latest = timeline.slice().reverse().find(function (week) {
            return week.observed;
        });
        if (
            selectedStudentWeek === null ||
            !timeline.some(function (week) {
                return week.study_week === selectedStudentWeek;
            })
        ) {
            selectedStudentWeek = latest ? latest.study_week : timeline[0].study_week;
        }

        var selector = document.createElement("div");
        selector.className = "c3-week-selector";
        selector.setAttribute("role", "group");
        selector.setAttribute("aria-label", "Select an observed study week");
        var detail = document.createElement("section");
        detail.className = "c3-student-selected-week";
        var weekButtons = [];
        timeline.forEach(function (week) {
            var button = document.createElement("button");
            button.type = "button";
            button.className = "c3-week-selector__button";
            button.setAttribute(
                "aria-label",
                week.week_label + (week.observed
                    ? " — observation recorded"
                    : " — no observation")
            );
            button.setAttribute(
                "aria-pressed",
                String(week.study_week === selectedStudentWeek)
            );
            appendText(button, "strong", "", week.week_label.replace("Week ", "W"));
            appendText(
                button,
                "span",
                "",
                week.observed ? "Recorded" : "No data"
            );
            button.addEventListener("click", function () {
                selectedStudentWeek = week.study_week;
                weekButtons.forEach(function (item) {
                    item.setAttribute(
                        "aria-pressed",
                        String(Number(item.dataset.week) === selectedStudentWeek)
                    );
                });
                renderStudentSelectedWeek(detail, week);
            });
            button.dataset.week = String(week.study_week);
            weekButtons.push(button);
            selector.appendChild(button);
        });
        userParticipantCharts.appendChild(selector);

        var selected = timeline.find(function (week) {
            return week.study_week === selectedStudentWeek;
        });
        if (selected) {
            renderStudentSelectedWeek(detail, selected);
            userParticipantCharts.appendChild(detail);
        }

        var chartGrid = document.createElement("div");
        chartGrid.className = "c3-student-chart-grid";
        var labels = timeline.map(function (week) {
            return week.week_label;
        });
        var valuesFor = function (field) {
            return timeline.map(function (week) {
                var value = week.observed && week.values
                    ? week.values[field]
                    : null;
                return value === undefined ? null : value;
            });
        };
        renderStudentChart(
            chartGrid,
            "AI-assisted and independent study share",
            labels,
            [
                {
                    field: "ai_study_share",
                    label: "AI Study Share (%)",
                    axisTitle: "Share (%)",
                    color: "#6a3fa3",
                    values: valuesFor("ai_study_share")
                },
                {
                    field: "independent_study_share",
                    label: "Independent Study Share (%)",
                    axisTitle: "Share (%)",
                    color: "#0f766e",
                    values: valuesFor("independent_study_share")
                }
            ],
            100
        );
        renderStudentChart(
            chartGrid,
            "Total study time",
            labels,
            [{
                field: "total_study_hours",
                label: "Total study hours",
                axisTitle: "Hours",
                color: "#1a4480",
                values: valuesFor("total_study_hours")
            }],
            undefined
        );
        renderStudentChart(
            chartGrid,
            "Prompt frequency",
            labels,
            [{
                field: "prompt_frequency",
                label: "Prompts",
                axisTitle: "Prompts per week",
                color: "#b45309",
                values: valuesFor("prompt_frequency")
            }],
            undefined
        );
        userParticipantCharts.appendChild(chartGrid);
    }


    function renderStudentPatternEvidence(analysis) {
        var explanation = analysis.why_this_pattern || {};
        var pattern = analysis.observed_pattern || {};
        if (userKeyInsight) {
            userKeyInsight.replaceChildren();
            var card = document.createElement("article");
            card.className = "c3-key-insight";
            appendText(
                card,
                "h4",
                "",
                explanation.pattern ||
                    pattern.current_pattern ||
                    "Insufficient Evidence"
            );
            appendText(
                card,
                "span",
                "c3-student-overview__label",
                "EVIDENCE LEVEL · " +
                    (explanation.evidence_level || "Insufficient Evidence")
            );
            var evidenceDisclosure = document.createElement("details");
            evidenceDisclosure.className = "c3-pattern-evidence-disclosure";
            appendText(
                evidenceDisclosure,
                "summary",
                "",
                "Why this pattern?"
            );
            var evidenceContent = document.createElement("div");
            evidenceContent.className = "c3-pattern-evidence-content";
            appendText(
                evidenceContent,
                "p",
                "c3-student-insight__text",
                explanation.explanation ||
                    "There is not enough comparable evidence to describe a pattern yet."
            );
            if (explanation.weeks_used && explanation.weeks_used.length) {
                appendText(
                    evidenceContent,
                    "p",
                    "c3-key-insight__meta",
                    "Weeks considered: " + explanation.weeks_used.join(", ")
                );
            }
            if (
                explanation.supporting_indicators &&
                explanation.supporting_indicators.length
            ) {
                var indicators = document.createElement("ul");
                indicators.className = "c3-evidence-indicators";
                explanation.supporting_indicators.forEach(function (indicator) {
                    appendText(indicators, "li", "", indicator);
                });
                evidenceContent.appendChild(indicators);
            }
            if (explanation.changes && explanation.changes.length) {
                var changes = document.createElement("ul");
                changes.className = "c3-evidence-changes";
                explanation.changes.forEach(function (change) {
                    var previousValue =
                        change.previous_value === null ||
                        change.previous_value === undefined
                            ? "Not reported"
                            : typeof change.previous_value === "number"
                                ? change.previous_value.toFixed(1)
                                : String(change.previous_value);
                    var currentValue =
                        change.current_value === null ||
                        change.current_value === undefined
                            ? "Not reported"
                            : typeof change.current_value === "number"
                                ? change.current_value.toFixed(1)
                                : String(change.current_value);
                    var valueText =
                        (change.indicator || "Indicator") + ": " +
                        previousValue +
                        " → " +
                        currentValue;
                    if (change.from_week && change.to_week) {
                        valueText += " (" + change.from_week + " to " +
                            change.to_week + ")";
                    }
                    if (
                        change.absolute_change !== null &&
                        change.absolute_change !== undefined
                    ) {
                        valueText += " · change " +
                            formatUserMetric(
                                change.absolute_change,
                                ""
                            ) +
                            (change.unit ? " " + change.unit : "");
                    }
                    if (change.direction) {
                        valueText += " · " + change.direction;
                    }
                    if (change.interpretation) {
                        valueText += " — " + change.interpretation;
                    }
                    appendText(changes, "li", "", valueText);
                });
                evidenceContent.appendChild(changes);
            }
            appendText(
                evidenceContent,
                "small",
                "c3-data-note",
                "This is a description of observed responses, not a cause or diagnosis."
            );
            evidenceDisclosure.appendChild(evidenceContent);
            card.appendChild(evidenceDisclosure);
            userKeyInsight.appendChild(card);
        }

        if (!studentPatternTransitions) {
            return;
        }
        studentPatternTransitions.replaceChildren();
        var transitions = pattern.transitions || [];
        if (!transitions.length) {
            appendText(
                studentPatternTransitions,
                "p",
                "c3-user-data__empty",
                "No supported pattern-state transition was identified in the available observations."
            );
            return;
        }
        transitions.forEach(function (transition) {
            var item = document.createElement("article");
            item.className = "c3-pattern-transition";
            appendText(
                item,
                "h5",
                "",
                (transition.from_week || transition.transition_week) +
                    (transition.to_week
                        ? " → " + transition.to_week
                        : "") +
                    " · " +
                    (transition.previous_pattern || "Earlier pattern") +
                    " → " +
                    (transition.current_pattern || "Current pattern")
            );
            if (transition.interpretation) {
                appendText(item, "p", "", transition.interpretation);
            }
            if (
                transition.indicators_responsible &&
                transition.indicators_responsible.length
            ) {
                appendText(
                    item,
                    "small",
                    "",
                    "Indicators: " +
                        transition.indicators_responsible.join(", ")
                );
            }
            if (
                transition.evidence &&
                transition.evidence.explanation
            ) {
                appendText(
                    item,
                    "p",
                    "c3-data-note",
                    transition.evidence.explanation
                );
            }
            studentPatternTransitions.appendChild(item);
        });
    }


    function renderStudentLimitations(analysis) {
        if (!studentLimitationsContent) {
            return;
        }
        studentLimitationsContent.replaceChildren();
        var limitations = analysis.limitations || [];
        if (limitations.length) {
            var list = document.createElement("ul");
            list.className = "c3-student-limitations-list";
            limitations.forEach(function (limitation) {
                appendText(list, "li", "", limitation);
            });
            studentLimitationsContent.appendChild(list);
        } else {
            appendText(
                studentLimitationsContent,
                "p",
                "",
                "No additional limitations were returned."
            );
        }

        var missingValues =
            analysis.data_coverage &&
            analysis.data_coverage.missing_values_by_indicator || {};
        var missingIndicators = Object.keys(missingValues).filter(
            function (indicator) {
                return missingValues[indicator].missing_or_undefined_count > 0;
            }
        );
        if (missingIndicators.length) {
            var details = document.createElement("details");
            details.className = "c3-student-missing-values";
            appendText(
                details,
                "summary",
                "",
                "Items with missing or undefined responses"
            );
            var missingList = document.createElement("ul");
            missingIndicators.forEach(function (indicator) {
                var entry = missingValues[indicator];
                appendText(
                    missingList,
                    "li",
                    "",
                    studentFieldLabel(indicator) + ": " +
                        entry.missing_or_undefined_count +
                        " missing or undefined response(s)"
                );
            });
            details.appendChild(missingList);
            studentLimitationsContent.appendChild(details);
        }
    }


    function renderStudentGoalOptions(recommendations) {
        if (!studentGoal || !studentGoalSelect) {
            return;
        }
        studentGoalSelect.replaceChildren();
        var noGoal = document.createElement("option");
        noGoal.value = "";
        noGoal.textContent = "No focus selected";
        studentGoalSelect.appendChild(noGoal);
        var options = [];
        (recommendations || []).forEach(function (recommendation) {
            (recommendation.next_week_goal_options || []).forEach(
                function (goal) {
                    if (
                        goal &&
                        goal.goal_id &&
                        goal.text &&
                        !options.some(function (item) {
                            return item.goal_id === goal.goal_id;
                        })
                    ) {
                        options.push({
                            goal_id: goal.goal_id,
                            text: goal.text,
                            recommendation: recommendation.title
                        });
                    }
                }
            );
        });
        options.forEach(function (item) {
            var option = document.createElement("option");
            option.value = item.goal_id;
            option.textContent = item.recommendation + " — " + item.text;
            studentGoalSelect.appendChild(option);
        });
        studentGoal.hidden = options.length === 0;
        if (studentGoalStatus) {
            studentGoalStatus.textContent =
                "Your selection is a personal prompt and is not saved or sent.";
        }
    }


    function renderPersonalAnalysis(payload, userCode, userRecords) {
        var profile = payload.profile || {};
        var studentAnalysis = payload.student_analysis || {};
        var latest = profile.latest;
        if (!latest) {
            [
                userCurrentPattern,
                userKeyInsight,
                userRecommendations
            ].forEach(function (element) {
                clearAndAppend(
                    element,
                    "p",
                    "",
                    "Personal analysis is not available for this check-in."
                );
            });
            return;
        }

        if (userCurrentPattern) {
            userCurrentPattern.replaceChildren();
            var observedPattern = studentAnalysis.observed_pattern || {};
            var coverage = studentAnalysis.data_coverage || {};

            var patternCard = document.createElement("article");
            patternCard.className = "c3-snapshot-pattern";
            appendText(patternCard, "span", "c3-snapshot-pattern__label", "CURRENT OBSERVED PATTERN");
            appendText(
                patternCard,
                "strong",
                "c3-snapshot-pattern__value",
                observedPattern.current_pattern || "Insufficient Evidence"
            );

            var latestWeekLabel = latest.study_week || "Latest observed week";
            var patternMeta = [
                latestWeekLabel,
                (observedPattern.evidence_level ||
                    "Insufficient Evidence") + " evidence"
            ].join(" · ");
            appendText(
                patternCard,
                "span",
                "c3-snapshot-pattern__meta",
                patternMeta
            );
            userCurrentPattern.appendChild(patternCard);

            var snapshotDetails = document.createElement("div");
            snapshotDetails.className = "c3-snapshot-details";

            var primaryMetric = document.createElement("div");
            primaryMetric.className = "c3-snapshot-primary";
            appendText(primaryMetric, "span", "", "AI-assisted study share");
            appendText(
                primaryMetric,
                "strong",
                "",
                formatUserMetric(latest.ai_study_share, "%")
            );
            var latestWeek = (profile.weekly || []).find(function (week) {
                return week.study_week === latest.study_week;
            });
            var shareChange = latest.change_in_ai_study_share;
            var comparisonText = "Current week";
            if (
                latestWeek &&
                latestWeek.previous_available_week &&
                shareChange !== null &&
                shareChange !== undefined &&
                Number.isFinite(Number(shareChange))
            ) {
                var change = Number(shareChange);
                var direction = change > 0 ? "↑ " : change < 0 ? "↓ " : "";
                comparisonText = change === 0
                    ? "No change from " + latestWeek.previous_available_week
                    : direction + Math.abs(change).toFixed(1) +
                        " percentage points from " +
                        latestWeek.previous_available_week;
            } else if (latest.ai_study_share === null) {
                comparisonText = "Not available for this check-in";
            }
            appendText(primaryMetric, "span", "c3-snapshot-comparison", comparisonText);
            snapshotDetails.appendChild(primaryMetric);

            var supportingMetrics = document.createElement("dl");
            supportingMetrics.className = "c3-snapshot-support";
            [
                [
                    "Independent Study Share",
                    formatUserMetric(latest.independent_study_share, "%")
                ],
                ["Study Hours", formatUserMetric(latest.total_study_hours, " hrs")],
                [
                    "Prompt Frequency",
                    formatUserMetric(latest.prompt_frequency, " prompts")
                ]
            ].forEach(function (item) {
                var metric = document.createElement("div");
                metric.className = "c3-snapshot-support__item";
                appendText(metric, "dt", "", item[0]);
                appendText(metric, "dd", "", item[1]);
                supportingMetrics.appendChild(metric);
            });
            snapshotDetails.appendChild(supportingMetrics);

            var coverageSummary = document.createElement("dl");
            coverageSummary.className = "c3-snapshot-coverage";
            [
                [
                    "Overall six-week pattern",
                    observedPattern.overall_six_week_pattern ||
                        "Insufficient Evidence"
                ],
                [
                    "Observed weeks",
                    String(coverage.number_of_observations || 0) + " of 6"
                ],
                [
                    "Trajectory",
                    coverage.trajectory_complete ? "Complete" : "Incomplete"
                ],
                [
                    "Latest observed week",
                    latestWeekLabel
                ]
            ].forEach(function (item) {
                var metric = document.createElement("div");
                metric.className = "c3-snapshot-coverage__item";
                appendText(metric, "dt", "", item[0]);
                appendText(metric, "dd", "", item[1]);
                coverageSummary.appendChild(metric);
            });
            snapshotDetails.appendChild(coverageSummary);

            if (coverage.missing_weeks && coverage.missing_weeks.length) {
                appendText(
                    snapshotDetails,
                    "p",
                    "c3-snapshot-coverage__missing",
                    "Missing weeks: " + coverage.missing_weeks.join(", ") +
                        ". These weeks remain unobserved."
                );
            }

            userCurrentPattern.appendChild(snapshotDetails);
        }

        if (userKeyInsight) {
            userKeyInsight.replaceChildren();
            var explanation = studentAnalysis.why_this_pattern || {};
            if (explanation.explanation) {
                var explanationCard = document.createElement("article");
                explanationCard.className = "c3-key-insight";
                appendText(
                    explanationCard,
                    "p",
                    "c3-student-insight__text",
                    explanation.explanation
                );
                if (
                    explanation.supporting_indicators &&
                    explanation.supporting_indicators.length
                ) {
                    appendText(
                        explanationCard,
                        "small",
                        "c3-key-insight__meta",
                        "Indicators: " +
                            explanation.supporting_indicators.join(", ")
                    );
                }
                if (explanation.weeks_used && explanation.weeks_used.length) {
                    appendText(
                        explanationCard,
                        "small",
                        "c3-key-insight__meta",
                        "Evidence weeks: " + explanation.weeks_used.join(", ") +
                            ". Evidence level: " +
                            (explanation.evidence_level ||
                                "Insufficient Evidence") +
                            "."
                    );
                }
                userKeyInsight.appendChild(explanationCard);
            } else {
                var insights = (profile.key_insights || []).slice(0, 1);
                if (insights.length) {
                    insights.forEach(function (insight) {
                        var card = document.createElement("article");
                        card.className = "c3-key-insight";
                        appendText(
                            card,
                            "p",
                            "c3-student-insight__text",
                            insight.statement
                        );
                        var values = document.createElement("ul");
                        values.className = "c3-key-insight__values";
                        ((insight.evidence && insight.evidence.values) || [])
                            .forEach(function (observation) {
                                var observedMeasures = [
                                    ["ai_study_share", "AI Study Share"],
                                    [
                                        "independent_study_share",
                                        "Independent Study Share"
                                    ]
                                ];
                                var measured = observedMeasures
                                    .filter(function (measure) {
                                        return observation.values[measure[0]] !== null &&
                                            observation.values[measure[0]] !== undefined;
                                    })
                                    .map(function (measure) {
                                        return measure[1] + " " +
                                            formatUserMetric(
                                                observation.values[measure[0]],
                                                "%"
                                            );
                                    });
                                if (measured.length) {
                                    appendText(
                                        values,
                                        "li",
                                        "",
                                        observation.week + " — " + measured.join("; ")
                                    );
                                }
                            });
                        if (values.childElementCount) {
                            card.appendChild(values);
                        }
                        appendText(
                            card,
                            "small",
                            "c3-key-insight__meta",
                            "Observed: " + insight.observed_weeks.join(" → ") +
                                ". This describes a pattern, not a cause."
                        );
                        userKeyInsight.appendChild(card);
                    });
                } else {
                    appendText(
                        userKeyInsight,
                        "p",
                        "",
                        "No insight can be generated because there are no valid comparable measures. Add another check-in with valid study-hour values to build an evidence-based pattern."
                    );
                }
            }
        }

        if (userRecommendations) {
            userRecommendations.replaceChildren();
            var recommendations = studentAnalysis.recommendations ||
                payload.recommendations ||
                [];
            var recommendationProfile =
                studentAnalysis.recommendation_profile;
            if (recommendationProfile) {
                var profileCard = document.createElement("section");
                profileCard.className =
                    "c3-student-recommendation__profile";
                appendText(
                    profileCard,
                    "h4",
                    "",
                    recommendationProfile.title || "Baseline Study Profile"
                );
                appendText(
                    profileCard,
                    "p",
                    "",
                    recommendationProfile.main_observation ||
                        "Your recommendations use the indicators available in your weekly check-ins."
                );
                if (
                    recommendationProfile.baseline_observation &&
                    recommendationProfile.baseline_week !==
                        recommendationProfile.current_week
                ) {
                    appendText(
                        profileCard,
                        "p",
                        "",
                        recommendationProfile.baseline_week +
                            " baseline: " +
                            recommendationProfile.baseline_observation
                    );
                }
                if (recommendationProfile.evidence_level) {
                    appendText(
                        profileCard,
                        "small",
                        "c3-data-note",
                        "Profile evidence: " +
                            recommendationProfile.evidence_level
                    );
                }
                if (
                    recommendationProfile.unavailable_indicators &&
                    recommendationProfile.unavailable_indicators.length
                ) {
                    appendText(
                        profileCard,
                        "small",
                        "c3-data-note",
                        "Not available or not measured: " +
                            recommendationProfile.unavailable_indicators.join(", ")
                    );
                }
                userRecommendations.appendChild(profileCard);
            }
            var tracking;
            try {
                tracking = recordShownRecommendations(
                    userCode,
                    latest,
                    recommendations
                );
            } catch (error) {
                tracking = [];
                appendText(
                    userRecommendations,
                    "p",
                    "is-error",
                    "Suggestion feedback could not be saved in this browser."
                );
                console.error("Could not save recommendation display event:", error);
            }
            if (tracking.length) {
                reconcileRecommendationFollowUps(userRecords, tracking);
                renderRecommendationTrackingSummary(tracking);
            }
            if (recommendations.length === 0) {
                appendText(
                    userRecommendations,
                    "p",
                    "",
                    studentAnalysis.recommendation_message ||
                        "Your six-week pattern is not yet clear enough to provide a personalised recommendation."
                );
                if (
                    studentAnalysis.additional_information_that_would_help
                ) {
                    appendText(
                        userRecommendations,
                        "small",
                        "c3-data-note",
                        "What would help: " +
                            studentAnalysis.additional_information_that_would_help
                    );
                }
            } else {
                recommendations.slice(0, 3).forEach(function (recommendation) {
                    var card = document.createElement("article");
                    card.className = "c3-student-recommendation";
                    card.dataset.category = recommendation.category || "";
                    var trackingEvent = tracking.find(function (event) {
                        return event.user_code === userCode &&
                            event.shown_week === latest.study_week &&
                            event.recommendation_id ===
                                recommendation.recommendation_id;
                    });
                    appendText(
                        card,
                        "span",
                        "c3-student-recommendation__eyebrow",
                        "SUGGESTED NEXT STEP"
                    );
                    appendText(card, "h4", "", recommendation.title);
                    var guidance = document.createElement("div");
                    guidance.className =
                        "c3-student-recommendation__guidance";
                    appendText(
                        guidance,
                        "p",
                        "",
                        recommendation.recommendation ||
                            recommendation.action ||
                            recommendation.recommendation_text ||
                            recommendation.guidance
                    );
                    card.appendChild(guidance);

                    var why = document.createElement("section");
                    why.className = "c3-student-recommendation__why";
                    appendText(why, "h5", "", "Why this suggestion?");
                    appendText(
                        why,
                        "p",
                        "c3-student-recommendation__reason",
                        recommendation.why ||
                            recommendation.why_this_was_suggested ||
                            recommendation.reason ||
                            recommendation.evidence ||
                            recommendation.guidance
                    );
                    card.appendChild(why);

                    if (
                        recommendation.supporting_indicators &&
                        recommendation.supporting_indicators.length
                    ) {
                        appendText(
                            card,
                            "small",
                            "c3-student-recommendation__pattern",
                            "Indicators: " +
                                recommendation.supporting_indicators.join(", ")
                        );
                    }
                    if (
                        recommendation.supporting_evidence &&
                        recommendation.supporting_evidence.length
                    ) {
                        var evidence = document.createElement("section");
                        evidence.className =
                            "c3-student-recommendation__evidence-values";
                        appendText(evidence, "h5", "", "Observed evidence");
                        var evidenceList = document.createElement("ul");
                        recommendation.supporting_evidence.forEach(
                            function (item) {
                                appendText(
                                    evidenceList,
                                    "li",
                                    "",
                                    item.indicator + ": " + item.value +
                                        " (" + item.week + ")"
                                );
                            }
                        );
                        evidence.appendChild(evidenceList);
                        card.appendChild(evidence);
                    }

                    var context = document.createElement("div");
                    context.className =
                        "c3-student-recommendation__context";
                    appendText(
                        context,
                        "h5",
                        "",
                        "Based on your check-ins"
                    );
                    appendText(
                        context,
                        "small",
                        "c3-student-recommendation__pattern",
                        studentAnalysis.observed_pattern &&
                            studentAnalysis.observed_pattern.current_pattern ||
                            recommendation.applicable_user_pattern ||
                            "Your reported study pattern"
                    );
                    appendText(
                        context,
                        "small",
                        "c3-student-recommendation__week",
                        recommendation.supporting_weeks &&
                            recommendation.supporting_weeks.length
                            ? "Evidence weeks: " +
                                recommendation.supporting_weeks.join(", ")
                            : "Based on your " + latest.study_week + " check-in"
                    );
                    appendText(
                        context,
                        "small",
                        "c3-student-recommendation__week",
                        "Evidence level: " +
                            (recommendation.evidence_level ||
                                "Insufficient Evidence")
                    );
                    if (trackingEvent && trackingEvent.first_suggested_week) {
                        appendText(
                            context,
                            "small",
                            "c3-student-recommendation__week",
                            "First suggested: " +
                                trackingEvent.first_suggested_week +
                                (trackingEvent.last_suggested_week
                                    ? " · Last shown: " +
                                        trackingEvent.last_suggested_week
                                    : "")
                        );
                    }
                    card.appendChild(context);

                    if (
                        recommendation.limitations &&
                        recommendation.limitations.length
                    ) {
                        appendText(
                            card,
                            "small",
                            "c3-data-note",
                            "Limitations: " +
                                recommendation.limitations.join(" ")
                        );
                    }

                    var source = recommendation.source;
                    if (source && source.url && source.citation) {
                        var research =
                            document.createElement("details");
                        research.className =
                            "c3-student-recommendation__research";
                        appendText(
                            research,
                            "summary",
                            "",
                            "Research behind this suggestion"
                        );
                        var researchContent =
                            document.createElement("div");
                        researchContent.className =
                            "c3-student-recommendation__research-content";
                        var citation = document.createElement("a");
                        citation.className =
                            "c3-student-recommendation__source";
                        citation.href = source.url;
                        citation.target = "_blank";
                        citation.rel = "noopener noreferrer";
                        citation.textContent = source.citation;
                        researchContent.appendChild(citation);
                        if (source.evidence_summary) {
                            appendText(
                                researchContent,
                                "p",
                                "c3-student-recommendation__evidence",
                                source.evidence_summary
                            );
                        }
                        research.appendChild(researchContent);
                        card.appendChild(research);
                    }
                    if (trackingEvent) {
                        var feedbackForm = document.createElement("form");
                        feedbackForm.className =
                            "c3-recommendation-feedback";
                        appendText(
                            feedbackForm,
                            "h5",
                            "",
                            "Your response (optional)"
                        );
                        var actionStatusLabel =
                            document.createElement("label");
                        appendText(
                            actionStatusLabel,
                            "span",
                            "",
                            "Have you tried this suggestion?"
                        );
                        var actionStatusSelect =
                            document.createElement("select");
                        actionStatusSelect.className = "form-select";
                        actionStatusSelect.setAttribute(
                            "aria-label",
                            "Have you tried this suggestion?"
                        );
                        [
                            {value: "", label: "Choose one (optional)"},
                            {value: "Tried it", label: "Tried it"},
                            {value: "Not yet", label: "Not yet"},
                            {value: "Not relevant", label: "Not relevant"}
                        ].forEach(function (status) {
                            var option = document.createElement("option");
                            option.value = status.value;
                            option.textContent = status.label;
                            option.selected =
                                trackingEvent.action_status === status.value;
                            actionStatusSelect.appendChild(option);
                        });
                        actionStatusLabel.appendChild(actionStatusSelect);
                        feedbackForm.appendChild(actionStatusLabel);
                        var feedbackLabel = document.createElement("label");
                        var ratingSelect = document.createElement("select");
                        ratingSelect.className = "form-select";
                        ratingSelect.setAttribute(
                            "aria-label",
                            "Was this suggestion helpful?"
                        );
                        var emptyOption = document.createElement("option");
                        emptyOption.value = "";
                        emptyOption.textContent = "Choose one";
                        ratingSelect.appendChild(emptyOption);
                        [
                            {value: "1", label: "Not helpful"},
                            {value: "2", label: "A little helpful"},
                            {value: "3", label: "Somewhat helpful"},
                            {value: "4", label: "Very helpful"},
                            {value: "5", label: "Extremely helpful"}
                        ].forEach(function (rating) {
                            var option = document.createElement("option");
                            option.value = rating.value;
                            option.textContent = rating.label;
                            option.selected = String(
                                trackingEvent.helpfulness_rating
                            ) === rating.value;
                            ratingSelect.appendChild(option);
                        });
                        feedbackLabel.appendChild(ratingSelect);
                        feedbackForm.appendChild(feedbackLabel);
                        var feedbackText = document.createElement("textarea");
                        feedbackText.className = "form-input";
                        feedbackText.maxLength = 500;
                        feedbackText.rows = 2;
                        feedbackText.placeholder =
                            "Anything you'd like to tell us? (optional)";
                        feedbackText.setAttribute(
                            "aria-label",
                            "Anything you would like to tell us about this suggestion (optional)"
                        );
                        feedbackText.value =
                            trackingEvent.optional_feedback || "";
                        feedbackForm.appendChild(feedbackText);
                        var feedbackButton =
                            document.createElement("button");
                        feedbackButton.type = "submit";
                        feedbackButton.className = "btn btn--outline";
                        feedbackButton.textContent = "Save feedback";
                        feedbackForm.appendChild(feedbackButton);
                        feedbackForm.addEventListener(
                            "submit",
                            function (event) {
                                event.preventDefault();
                                var ratingValue = ratingSelect.value;
                                var comment = feedbackText.value.trim();
                                var actionStatus =
                                    actionStatusSelect.value || null;
                                if (!ratingValue && !comment && !actionStatus) {
                                    appendText(
                                        feedbackForm,
                                        "small",
                                        "is-error",
                                        "Choose an optional response, rating, or comment before saving."
                                    );
                                    return;
                                }
                                try {
                                    saveRecommendationFeedback(
                                        trackingEvent.tracking_event_id,
                                        ratingValue
                                            ? Number(ratingValue)
                                            : null,
                                        comment,
                                        actionStatus
                                    );
                                    feedbackButton.textContent =
                                        "Feedback saved";
                                } catch (error) {
                                    appendText(
                                        feedbackForm,
                                        "small",
                                        "is-error",
                                        "Feedback could not be saved in this browser."
                                    );
                                    console.error(
                                        "Could not save recommendation feedback:",
                                        error
                                    );
                                }
                            }
                        );
                        card.appendChild(feedbackForm);
                    }
                    userRecommendations.appendChild(card);
                });
            }
        }

        renderStudentJourneySummary(studentAnalysis);
        renderStudentTimeline(studentAnalysis);
        renderStudentTrendSummary(studentAnalysis);
        renderStudentPatternEvidence(studentAnalysis);
        renderStudentLimitations(studentAnalysis);
        renderStudentGoalOptions(
            studentAnalysis.recommendations || payload.recommendations || []
        );
    }


    function renderPreliminaryModelStatus(payload) {
        if (!preliminaryModelStatus) {
            return;
        }
        preliminaryModelStatus.classList.remove("is-error");
        preliminaryModelStatus.textContent = payload.message ||
            "Preliminary experiment status is unavailable.";
        if (payload.preliminary_model_available) {
            preliminaryModelStatus.textContent =
                "A preliminary model is available for prototype evaluation only. " +
                preliminaryModelStatus.textContent;
        }
    }


    function loadPreliminaryModelStatus() {
        if (!preliminaryModelStatus) {
            return;
        }
        fetch(PRELIMINARY_STATUS_URL)
            .then(function (response) {
                return response.json().then(function (data) {
                    if (!response.ok) {
                        throw new Error(
                            data.message ||
                                "Preliminary experiment status could not be loaded."
                        );
                    }
                    return data;
                });
            })
            .then(renderPreliminaryModelStatus)
            .catch(function (error) {
                preliminaryModelStatus.textContent =
                    "Preliminary experiment status could not be loaded: " +
                    error.message;
                preliminaryModelStatus.classList.add("is-error");
                console.error("Preliminary model status error:", error);
            });
    }


    function requestUserAnalysis(participantCode, records) {
        if (!userCurrentPattern) {
            return;
        }
        var participantRecords =
            records.filter(function (record) {
                return String(record.participant_reference) ===
                    String(participantCode);
            });
        userCurrentPattern.textContent =
            "Calculating your personal study pattern…";
        userCurrentPattern.classList.remove("is-error");
        clearAndAppend(
            userKeyInsight,
            "p",
            "",
            "Loading your evidence summary…"
        );
        clearAndAppend(
            studentPatternTransitions,
            "p",
            "c3-user-data__empty",
            "Loading pattern transitions…"
        );
        clearAndAppend(
            studentChangeSummary,
            "p",
            "c3-user-data__empty",
            "Loading week-to-week summaries…"
        );
        clearAndAppend(
            studentLimitationsContent,
            "p",
            "c3-user-data__empty",
            "Loading analysis limitations…"
        );
        clearAndAppend(
            userRecommendations,
            "p",
            "",
            "Checking whether the available evidence supports a suggestion…"
        );
        if (studentGoal) {
            studentGoal.hidden = true;
        }

        fetch(USER_ANALYSIS_URL, {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({records: participantRecords})
        })
            .then(function (response) {
                return response.text().then(function (body) {
                    var data;
                    try {
                        data = body ? JSON.parse(body) : {};
                    } catch (error) {
                        throw new Error(
                            "The analysis service returned an unreadable response (HTTP " +
                                response.status +
                                ")."
                        );
                    }
                    if (!response.ok) {
                        throw new Error(
                            (data && typeof data.message === "string"
                                ? data.message
                                : null) ||
                                "The analysis service returned HTTP " +
                                    response.status +
                                    "."
                        );
                    }
                    return data;
                });
            })
            .then(function (payload) {
                renderPersonalAnalysis(
                    payload,
                    participantCode,
                    participantRecords
                );
            })
            .catch(function (error) {
                userCurrentPattern.textContent =
                    "Your check-in is saved locally, but personal analysis could not be loaded: " +
                    error.message;
                userCurrentPattern.classList.add("is-error");
                clearAndAppend(
                    userParticipantCharts,
                    "p",
                    "c3-user-data__empty",
                    "Your saved check-ins are unchanged. Select “View saved analysis” to retry."
                );
                clearAndAppend(
                    userKeyInsight,
                    "p",
                    "c3-user-data__empty",
                    "Pattern evidence is unavailable because the analysis request did not complete."
                );
                clearAndAppend(
                    studentPatternTransitions,
                    "p",
                    "c3-user-data__empty",
                    "Pattern transitions are unavailable because the analysis request did not complete."
                );
                clearAndAppend(
                    studentChangeSummary,
                    "p",
                    "c3-user-data__empty",
                    "Week-to-week summaries are unavailable because the analysis request did not complete."
                );
                clearAndAppend(
                    studentLimitationsContent,
                    "p",
                    "c3-data-note",
                    "Analysis limitations are unavailable because the analysis request did not complete."
                );
                clearAndAppend(
                    userRecommendations,
                    "p",
                    "c3-user-data__empty",
                    "Recommendations are unavailable because the analysis request did not complete."
                );
                if (studentGoal) {
                    studentGoal.hidden = true;
                }
                console.error("User check-in analysis error:", error);
            });
    }


    function renderUserDashboard(selectedParticipant) {

        if (!userDataStatus || !userParticipantCharts) {
            return;
        }

        var records;

        try {
            records = readUserRecords();
        } catch (error) {
            userDataStatus.textContent =
                "Saved browser data could not be read. Clear the saved user data and try again.";
            userDataStatus.classList.add("is-error");
            if (clearUserDataBtn) {
                clearUserDataBtn.disabled = false;
            }
            console.error("User-entered Component 3 data error:", error);
            return;
        }

        userDataStatus.classList.remove("is-error");
        if (clearUserDataBtn) {
            clearUserDataBtn.disabled = records.length === 0;
        }

        if (records.length === 0) {
            activeUserParticipant = null;
            destroyUserCharts();
            userParticipantCharts.innerHTML =
                '<p class="c3-user-data__empty">Save a check-in to build your personal six-week timeline and evidence summary.</p>';
            userDataStatus.textContent =
                "No check-ins saved yet.";
            if (nextWeekCheckinButton) {
                nextWeekCheckinButton.disabled = false;
                nextWeekCheckinButton.textContent = "Enter your first check-in";
            }
            clearAndAppend(
                userCurrentPattern,
                "p",
                "c3-user-data__empty",
                "Your saved check-ins and six-week analysis will appear here."
            );
            clearAndAppend(
                userKeyInsight,
                "p",
                "",
                "Your observed pattern and its evidence will appear when enough comparable information is available."
            );
            clearAndAppend(
                userRecommendations,
                "p",
                "",
                "Suggestions appear only when your check-ins provide enough evidence."
            );
                if (studentPatternTransitions) {
                    clearAndAppend(
                        studentPatternTransitions,
                        "p",
                        "c3-user-data__empty",
                        "Pattern transitions will appear when enough consecutive observations are available."
                    );
                }
                if (studentChangeSummary) {
                    clearAndAppend(
                        studentChangeSummary,
                        "p",
                        "c3-user-data__empty",
                        "Week-to-week summaries will appear when analysis is available."
                    );
                }
                if (studentLimitationsContent) {
                    clearAndAppend(
                        studentLimitationsContent,
                        "p",
                        "c3-user-data__empty",
                        "Add a check-in to see the limitations that apply to your analysis."
                    );
                }
                if (studentGoal) {
                    studentGoal.hidden = true;
                }
            return;
        }

        var activeCode = selectedParticipant ||
            (studentProfileCodeInput && studentProfileCodeInput.value.trim());
        if (!activeCode) {
            activeUserParticipant = null;
            destroyUserCharts();
            userParticipantCharts.replaceChildren();
            appendText(
                userParticipantCharts,
                "p",
                "c3-user-data__empty",
                "Enter the private code used when saving these check-ins, then choose “View saved analysis”."
            );
            userDataStatus.textContent =
                "Saved check-ins are on this device. Enter your private code to load only its matching records.";
            clearAndAppend(
                userCurrentPattern,
                "p",
                "c3-user-data__empty",
                "Enter your private code below to load your saved study analysis."
            );
            clearAndAppend(
                userKeyInsight,
                "p",
                "",
                "Your evidence summary will appear after you load matching check-ins."
            );
            clearAndAppend(
                studentPatternTransitions,
                "p",
                "c3-user-data__empty",
                "Pattern transitions will appear after analysis."
            );
            clearAndAppend(
                studentChangeSummary,
                "p",
                "c3-user-data__empty",
                "Week-to-week summaries will appear after analysis."
            );
            clearAndAppend(
                studentLimitationsContent,
                "p",
                "c3-user-data__empty",
                "Analysis limitations will appear after analysis."
            );
            clearAndAppend(
                userRecommendations,
                "p",
                "",
                "Suggestions appear only when your check-ins provide enough evidence."
            );
            if (studentGoal) {
                studentGoal.hidden = true;
            }
            if (nextWeekCheckinButton) {
                nextWeekCheckinButton.disabled = false;
                nextWeekCheckinButton.textContent = "Enter your first check-in";
            }
            return;
        }

        var participantRecords =
            records.filter(function (record) {
                return String(record.participant_reference) === activeCode;
            }).sort(function (left, right) {
                return weekNumber(left) - weekNumber(right);
            });

        if (studentProfileCodeInput) {
            studentProfileCodeInput.value = activeCode;
        }
        if (participantRecords.length === 0) {
            activeUserParticipant = null;
            destroyUserCharts();
            userParticipantCharts.replaceChildren();
            appendText(
                userParticipantCharts,
                "p",
                "c3-user-data__empty",
                "No check-ins match the code entered on this device."
            );
            userDataStatus.textContent =
                "No saved check-ins match the private code entered.";
            clearAndAppend(
                userCurrentPattern,
                "p",
                "c3-user-data__empty",
                "No analysis is available for this code."
            );
            clearAndAppend(
                userKeyInsight,
                "p",
                "",
                "No evidence is available for this code."
            );
            clearAndAppend(
                studentPatternTransitions,
                "p",
                "c3-user-data__empty",
                "No pattern transitions are available."
            );
            clearAndAppend(
                studentChangeSummary,
                "p",
                "c3-user-data__empty",
                "No weekly summaries are available."
            );
            clearAndAppend(
                studentLimitationsContent,
                "p",
                "c3-user-data__empty",
                "No analysis limitations are available."
            );
            clearAndAppend(
                userRecommendations,
                "p",
                "",
                "No recommendation is generated without matching evidence."
            );
            if (studentGoal) {
                studentGoal.hidden = true;
            }
            if (nextWeekCheckinButton) {
                nextWeekCheckinButton.disabled = false;
                nextWeekCheckinButton.textContent = "Start Week 01 check-in";
            }
            return;
        }

        activeUserParticipant = activeCode;
        userDataStatus.textContent =
            participantRecords.length +
            " weekly " +
            (participantRecords.length === 1 ? "record" : "records") +
            " loaded for this private code. Ownership cannot be verified by this browser-only prototype.";

        if (nextWeekCheckinButton) {
            var observedWeeks = new Set(
                participantRecords.map(weekNumber)
            );
            var nextMissingWeek = [1, 2, 3, 4, 5, 6].find(
                function (week) {
                    return !observedWeeks.has(week);
                }
            );
            nextWeekCheckinButton.disabled = nextMissingWeek === undefined;
            nextWeekCheckinButton.textContent = nextMissingWeek === undefined
                ? "All six weeks are recorded"
                : "Add Week " + String(nextMissingWeek).padStart(2, "0");
        }

        destroyUserCharts();
        userParticipantCharts.replaceChildren();
        appendText(
            userParticipantCharts,
            "p",
            "c3-user-data__empty",
            "Loading your six-week analysis…"
        );
        requestUserAnalysis(activeCode, records);

    }


    function renderUserParticipantCharts(participantCode, records) {

        destroyUserCharts();
        userParticipantCharts.replaceChildren();

        var title = document.createElement("h3");
        title.className = "subsection-heading";
        title.textContent = "Study trends across your check-ins";
        userParticipantCharts.appendChild(title);

        var note = document.createElement("p");
        note.className = "c3-chart-description";
        note.textContent =
            "Each chart uses only your saved USER DATA. Missing optional ratings stay blank.";
        userParticipantCharts.appendChild(note);

        var chartDefinitions = [
            {
                id: "userStudyShareChart",
                title: "AI Study Share over time",
                type: "line",
                datasets: [
                    {
                        label: "AI Study Share (%)",
                        color: "#6a3fa3",
                        values: records.map(function (record) {
                            var total = Number(record.ai_study_hours) +
                                Number(record.independent_study_hours);
                            return total > 0
                                ? Number(record.ai_study_hours) / total * 100
                                : null;
                        })
                    }
                ],
                axisTitle: "AI Study Share (%)",
                axisMax: 100,
                group: "primary"
            },
            {
                id: "userPromptFrequencyChart",
                title: "Prompt frequency over time",
                type: "bar",
                datasets: [
                    {
                        label: "Prompts",
                        color: "#0f766e",
                        values: records.map(function (record) {
                            return Number(record.prompt_count);
                        })
                    }
                ],
                axisTitle: "Prompts per week",
                group: "primary"
            },
            {
                id: "userStudyHoursChart",
                title: "AI-assisted and independent study hours",
                type: "line",
                datasets: [
                    {
                        label: "AI-assisted hours",
                        color: "#1a4480",
                        values: records.map(function (record) {
                            return Number(record.ai_study_hours);
                        })
                    },
                    {
                        label: "Independent hours",
                        color: "#64748b",
                        values: records.map(function (record) {
                            return Number(record.independent_study_hours);
                        })
                    }
                ],
                axisTitle: "Hours per week",
                group: "primary"
            },
            {
                id: "userProductivityChart",
                title: "Perceived productivity",
                type: "line",
                datasets: [
                    {
                        label: "Self-reported rating",
                        color: "#1a4480",
                        values: records.map(function (record) {
                            var ratings = {
                                "Very unproductive": 1,
                                "Somewhat unproductive": 2,
                                "Neutral": 3,
                                "Somewhat productive": 4,
                                "Very productive": 5
                            };
                            return ratings[record.perceived_productivity] || null;
                        })
                    }
                ],
                axisTitle: "Ordered survey rating (1–5)",
                axisMax: 5,
                group: "supporting"
            },
            {
                id: "userWorkloadChart",
                title: "Workload / deadline pressure",
                type: "line",
                datasets: [
                    {
                        label: "Reported pressure",
                        color: "#64748b",
                        values: records.map(function (record) {
                            var pressure = {
                                "Low": 1,
                                "Moderate": 2,
                                "High": 3
                            };
                            return pressure[record.workload_pressure] || null;
                        })
                    }
                ],
                axisTitle: "Low=1, Moderate=2, High=3",
                axisMax: 3,
                group: "supporting"
            }
        ];

        var grid = document.createElement("div");
        grid.className = "c3-user-data__grid";
        var supportingDetails = document.createElement("details");
        supportingDetails.className = "c3-supporting-details c3-user-data__more";
        var supportingSummary = document.createElement("summary");
        supportingSummary.textContent = "More of your check-in data";
        supportingDetails.appendChild(supportingSummary);
        var supportingGrid = document.createElement("div");
        supportingGrid.className = "c3-user-data__grid";
        userParticipantCharts.appendChild(grid);
        userParticipantCharts.appendChild(supportingDetails);
        supportingDetails.appendChild(supportingGrid);
        supportingDetails.addEventListener("toggle", function () {
            if (supportingDetails.open) {
                window.requestAnimationFrame(function () {
                    resizeChartsWithin(supportingDetails);
                });
            }
        });

        chartDefinitions.forEach(function (definition) {
            var card = document.createElement("section");
            card.className = "c3-user-data__chart-card";

            var heading = document.createElement("h4");
            heading.textContent = definition.title;
            card.appendChild(heading);

            var chartWrap = document.createElement("div");
            chartWrap.className = "c3-user-data__chart-wrap";

            var canvas = document.createElement("canvas");
            canvas.id = definition.id;
            canvas.setAttribute("role", "img");
            canvas.setAttribute(
                "aria-label",
                definition.title + " for user code " + participantCode
            );
            chartWrap.appendChild(canvas);
            card.appendChild(chartWrap);
            (definition.group === "primary" ? grid : supportingGrid)
                .appendChild(card);

            var chartDatasets =
                definition.datasets.map(function (dataset) {
                    return {
                        label: dataset.label,
                        data: dataset.values,
                        borderColor: dataset.color,
                        backgroundColor: dataset.color,
                        pointRadius: 4,
                        borderWidth: 2,
                        tension: 0.25,
                        spanGaps: false,
                        fill: false,
                        borderRadius: definition.type === "bar" ? 4 : 0
                    };
                });

            if (typeof Chart !== "function") {
                renderUserSvgChart(definition, canvas, records);
                return;
            }

            userCharts.push(new Chart(canvas, {
                type: definition.type,
                data: {
                    labels: records.map(function (record) {
                        return record.study_week;
                    }),
                    datasets: chartDatasets
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        legend: {
                            display: chartDatasets.length > 1,
                            position: "bottom"
                        },
                        tooltip: {
                            callbacks: {
                                label: function (context) {
                                    var value = Number(context.parsed.y);
                                    return context.dataset.label + ": " +
                                        (Number.isFinite(value)
                                            ? value.toFixed(1)
                                            : "Not available");
                                }
                            }
                        }
                    },
                    scales: {
                        x: {
                            grid: { display: false },
                            title: { display: true, text: "Observation week" }
                        },
                        y: {
                            beginAtZero: true,
                            suggestedMax: definition.id === "userPromptDetailChart"
                                ? 5
                                : undefined,
                            title: { display: true, text: definition.axisTitle }
                        }
                    }
                }
            }));

            if (
                definition.id === "userShiftChart" &&
                definition.datasets[0].values.every(function (value) {
                    return value === null;
                })
            ) {
                var shiftNote = document.createElement("p");
                shiftNote.className = "c3-data-note";
                shiftNote.textContent =
                    "Study Pattern Shift needs at least two weeks with non-zero total study hours for this participant.";
                card.appendChild(shiftNote);
            }
        });

        var detailsSection = document.createElement("section");
        detailsSection.className = "c3-user-data__details";

        var detailsHeading = document.createElement("h4");
        detailsHeading.className = "c3-user-data__details-heading";
        detailsHeading.textContent = "Weekly record details";
        detailsSection.appendChild(detailsHeading);

        var detailsIntro = document.createElement("p");
        detailsIntro.className = "c3-user-data__details-intro";
        detailsIntro.textContent =
            "Review the values saved for each observation week. Optional items are marked when they were not reported.";
        detailsSection.appendChild(detailsIntro);

        records.forEach(function (record) {
            var weekCard = document.createElement("article");
            weekCard.className = "c3-user-data__week-card";

            var weekHeading = document.createElement("h5");
            weekHeading.className = "c3-user-data__week-heading";
            weekHeading.textContent = record.study_week;
            weekCard.appendChild(weekHeading);

            var fields = [
                {
                    label: "AI-assisted study",
                    value: record.ai_study_hours + " hours",
                    group: "study"
                },
                {
                    label: "Independent study",
                    value: record.independent_study_hours + " hours",
                    group: "study"
                },
                {
                    label: "AI-supported study sessions",
                    value: record.ai_sessions === undefined
                        ? "Not reported"
                        : record.ai_sessions,
                    group: "study"
                },
                {
                    label: "Academic prompts",
                    value: record.prompt_count,
                    group: "prompts"
                },
                {
                    label: "Primary prompt purpose",
                    value: record.prompt_purpose,
                    group: "prompts"
                },
                {
                    label: "Study methods",
                    value: Array.isArray(record.study_methods) &&
                        record.study_methods.length
                        ? record.study_methods.join(", ")
                        : "Not reported",
                    group: "additional"
                },
                {
                    label: "Perceived productivity",
                    value: record.perceived_productivity || "Not reported",
                    group: "additional"
                },
                {
                    label: "Workload pressure",
                    value: record.workload_pressure || "Not reported",
                    group: "additional"
                },
                {
                    label: "Prompt detail rating",
                    value: record.prompt_detail === undefined
                        ? "Not reported"
                        : record.prompt_detail + " / 5",
                    group: "additional"
                },
                {
                    label: "Other prompt purposes",
                    value: record.other_prompt_purposes || "Not reported",
                    group: "additional"
                },
                {
                    label: "Follow-up prompt behaviour",
                    value: record.follow_up_prompt_behaviour || "Not reported",
                    group: "additional"
                }
            ];

            [
                { key: "study", title: "Study time" },
                { key: "prompts", title: "Prompt activity" },
                { key: "additional", title: "Additional measures" }
            ].forEach(function (group) {
                var groupSection = document.createElement("section");
                groupSection.className = "c3-user-data__detail-group";

                var groupHeading = document.createElement("h6");
                groupHeading.textContent = group.title;
                groupSection.appendChild(groupHeading);

                var fieldGrid = document.createElement("dl");
                fieldGrid.className = "c3-user-data__field-grid";

                fields.filter(function (field) {
                    return field.group === group.key;
                }).forEach(function (field) {
                    var fieldItem = document.createElement("div");
                    fieldItem.className = "c3-user-data__field";

                    var label = document.createElement("dt");
                    label.textContent = field.label;

                    var value = document.createElement("dd");
                    value.textContent = String(field.value);
                    if (field.value === "Not reported") {
                        value.className = "c3-user-data__not-reported";
                    }

                    fieldItem.appendChild(label);
                    fieldItem.appendChild(value);
                    fieldGrid.appendChild(fieldItem);
                });

                groupSection.appendChild(fieldGrid);
                weekCard.appendChild(groupSection);
            });

            detailsSection.appendChild(weekCard);
        });
        userParticipantCharts.appendChild(detailsSection);

    }


    function getUserShiftValues(records) {

        var previousShares = null;

        return records.map(function (record) {
            var total =
                Number(record.ai_study_hours) +
                Number(record.independent_study_hours);

            if (!(total > 0)) {
                return null;
            }

            var aiShare =
                Number(record.ai_study_hours) / total * 100;
            var independentShare =
                Number(record.independent_study_hours) / total * 100;
            var shift = previousShares === null
                ? null
                : (
                    Math.abs(aiShare - previousShares.ai) +
                    Math.abs(independentShare - previousShares.independent)
                ) / 2;

            previousShares = {
                ai: aiShare,
                independent: independentShare
            };

            return shift;
        });

    }


    function saveUserRecord(record) {

        var records =
            readUserRecords();
        var existingIndex =
            records.findIndex(function (savedRecord) {
                return String(savedRecord.participant_reference) ===
                        String(record.participant_reference) &&
                    String(savedRecord.study_week) ===
                        String(record.study_week);
            });

        if (existingIndex === -1) {
            records.push(record);
        } else {
            records[existingIndex] = record;
        }

        window.localStorage.setItem(
            USER_RECORDS_KEY,
            JSON.stringify(records)
        );

    }


    /* ============================================================
       PART 3 — VALIDATION FUNCTIONS
       ============================================================ */

    function showFieldError(errorId, message) {

        var el =
            document.getElementById(errorId);

        if (el) {

            el.textContent = message;

            el.removeAttribute("hidden");

        }

    }


    function clearFieldError(errorId, inputId) {

        var el =
            document.getElementById(errorId);

        if (el) {

            el.textContent = "";

            el.setAttribute(
                "hidden",
                ""
            );

        }


        var input =
            document.getElementById(inputId);

        if (input) {

            input.classList.remove(
                "input--error"
            );

        }

    }


    function clearAllErrors() {

        REQUIRED_FIELDS.forEach(
            function (field) {

                clearFieldError(
                    field.errorId,
                    field.id
                );

            }
        );

    }


    function clientValidate(fieldIds) {

        var isValid = true;
        var fieldsToCheck = Array.isArray(fieldIds)
            ? REQUIRED_FIELDS.filter(function (field) {
                return fieldIds.indexOf(field.id) !== -1;
            })
            : REQUIRED_FIELDS;

        clearAllErrors();


        fieldsToCheck.forEach(
            function (field) {

                var input =
                    document.getElementById(
                        field.id
                    );


                if (!input) {

                    return;

                }


                var val =
                    input.value.trim();


                if (!val) {

                    showFieldError(
                        field.errorId,
                        field.label +
                            " is required."
                    );

                    input.classList.add(
                        "input--error"
                    );

                    isValid = false;

                }

                else if (
                    field.id ===
                        "ai_study_hours" ||

                    field.id ===
                        "independent_study_hours"
                ) {

                    var num =
                        parseFloat(val);


                    if (
                        !Number.isFinite(num) ||
                        num < 0 ||
                        num > 168
                    ) {

                        showFieldError(
                            field.errorId,
                            field.label +
                                " must be between 0 and 168 hours."
                        );

                        input.classList.add(
                            "input--error"
                        );

                        isValid = false;

                    }

                }

                else if (
                    field.id ===
                    "prompt_count"
                ) {

                    var pCount =
                        Number(val);


                    if (
                        !Number.isInteger(
                            pCount
                        ) ||
                        pCount < 0 ||
                        pCount > 2000
                    ) {

                        showFieldError(
                            field.errorId,
                            "Prompt count must be a non-negative whole number."
                        );

                        input.classList.add(
                            "input--error"
                        );

                        isValid = false;

                    }

                }

            }
        );

        var participantCode =
            document.getElementById("participant_reference");
        if (
            (!Array.isArray(fieldIds) ||
                fieldIds.indexOf("participant_reference") !== -1) &&
            participantCode &&
            participantCode.value.trim() &&
            !/^[A-Za-z0-9-]{1,20}$/.test(participantCode.value.trim())
        ) {
            showFieldError(
                "ref_error",
                "Use 1-20 letters, numbers, or hyphens only; do not enter personal identifiers."
            );
            participantCode.classList.add("input--error");
            isValid = false;
        }

        var sessionsInput =
            document.getElementById("ai_sessions");
        var shouldCheckSessions =
            !Array.isArray(fieldIds) ||
            fieldIds.indexOf("ai_sessions") !== -1;
        if (
            shouldCheckSessions &&
            sessionsInput &&
            sessionsInput.value.trim()
        ) {
            var sessions = Number(sessionsInput.value);
            if (
                !Number.isInteger(sessions) ||
                sessions < 0 ||
                sessions > 2000
            ) {
                showFieldError(
                    "ai_sessions_error",
                    "AI-supported study sessions must be a whole number from 0 to 2000."
                );
                sessionsInput.classList.add("input--error");
                isValid = false;
            } else {
                clearFieldError("ai_sessions_error", "ai_sessions");
            }
        } else if (shouldCheckSessions && sessionsInput) {
            clearFieldError("ai_sessions_error", "ai_sessions");
        }

        return isValid;

    }


    function updateCheckinReview() {
        var summary = document.getElementById("checkinReviewSummary");
        if (!summary) {
            return;
        }
        summary.replaceChildren();

        var studyMethods = Array.from(
            document.getElementById("study_methods").selectedOptions
        ).map(function (option) {
            return option.value;
        });
        var otherPurposes = Array.from(
            document.getElementById("other_prompt_purposes").selectedOptions
        ).map(function (option) {
            return option.value;
        });
        var rows = [
            [
                "Study week",
                document.getElementById("study_week").value || "Not selected"
            ],
            [
                "AI-assisted study",
                document.getElementById("ai_study_hours").value
                    ? document.getElementById("ai_study_hours").value + " hours"
                    : "Not entered"
            ],
            [
                "Independent study",
                document.getElementById("independent_study_hours").value
                    ? document.getElementById("independent_study_hours").value + " hours"
                    : "Not entered"
            ],
            [
                "Learning activity",
                document.getElementById("learning_activity").value ||
                    "Not selected"
            ],
            [
                "Workload / deadline pressure",
                document.getElementById("workload_pressure").value ||
                    "Not reported"
            ],
            [
                "Study methods",
                studyMethods.length ? studyMethods.join(", ") : "Not reported"
            ],
            [
                "Academic prompts",
                document.getElementById("prompt_count").value ||
                    "Not entered"
            ],
            [
                    "Main prompt purpose",
                    document.getElementById("prompt_purpose").value ||
                        "Not selected"
            ],
            [
                    "Prompt detail",
                    document.getElementById("prompt_detail").value
                        ? document.getElementById("prompt_detail").value + " / 5"
                        : "Not reported"
            ],
            [
                    "Follow-up prompts",
                    document.getElementById(
                        "follow_up_prompt_behaviour"
                    ).value || "Not reported"
            ],
            [
                    "AI-supported study sessions",
                    document.getElementById("ai_sessions").value ||
                        "Not reported"
            ],
            [
                    "Other prompt purposes",
                    otherPurposes.length
                        ? otherPurposes.join(", ")
                        : "Not reported"
            ],
            [
                    "Perceived productivity",
                    document.getElementById("perceived_productivity").value ||
                        "Not reported"
            ]
        ];

        rows.forEach(function (row) {
            var item = document.createElement("div");
            appendText(item, "dt", "", row[0]);
            appendText(item, "dd", "", row[1]);
            summary.appendChild(item);
        });
    }


    function showCheckinStep(step, shouldFocus) {
        activeCheckinStep = Math.max(1, Math.min(5, step));

        document.querySelectorAll("[data-checkin-step]").forEach(
            function (fieldset) {
                fieldset.hidden =
                    Number(fieldset.dataset.checkinStep) !== activeCheckinStep;
            }
        );
        document.querySelectorAll("[data-checkin-actions]").forEach(
            function (actions) {
                actions.hidden =
                    Number(actions.dataset.checkinActions) !== activeCheckinStep;
            }
        );
        document.querySelectorAll("[data-checkin-progress]").forEach(
            function (item) {
                var itemStep = Number(item.dataset.checkinProgress);
                item.classList.toggle(
                    "is-complete",
                    itemStep < activeCheckinStep
                );
                item.classList.toggle(
                    "is-current",
                    itemStep === activeCheckinStep
                );
                if (itemStep === activeCheckinStep) {
                    item.setAttribute("aria-current", "step");
                } else {
                    item.removeAttribute("aria-current");
                }
            }
        );

        if (activeCheckinStep === 5) {
            updateCheckinReview();
        }
        if (shouldFocus) {
            var activeFieldset = document.querySelector(
                '[data-checkin-step="' + activeCheckinStep + '"]'
            );
            var legend = activeFieldset && activeFieldset.querySelector("legend");
            if (legend) {
                legend.tabIndex = -1;
                legend.focus();
            }
        }
    }


    function validateCheckinStep(step) {
        var fieldIds = CHECKIN_STEP_FIELDS[step];
        return fieldIds === null
            ? clientValidate()
            : clientValidate(fieldIds);
    }


    function buildPayload() {

        var payload = {

            participant_reference:
                document.getElementById(
                    "participant_reference"
                ).value.trim(),

            study_week:
                document.getElementById(
                    "study_week"
                ).value.trim(),

            ai_study_hours:
                parseFloat(
                    document.getElementById(
                        "ai_study_hours"
                    ).value.trim()
                ),

            independent_study_hours:
                parseFloat(
                    document.getElementById(
                        "independent_study_hours"
                    ).value.trim()
                ),

            learning_activity:
                document.getElementById(
                    "learning_activity"
                ).value.trim(),

            prompt_count:
                parseInt(
                    document.getElementById(
                        "prompt_count"
                    ).value.trim(),
                    10
                ),

            prompt_purpose:
                document.getElementById(
                    "prompt_purpose"
                ).value.trim()

        };

        var studyMethods =
            Array.from(
                document.getElementById("study_methods").selectedOptions
            ).map(function (option) {
                return option.value;
            });

        if (studyMethods.length > 0) {
            payload.study_methods = studyMethods;
        }

        var otherPurposes =
            Array.from(
                document.getElementById("other_prompt_purposes").selectedOptions
            ).map(function (option) {
                return option.value;
            });
        if (otherPurposes.length > 0) {
            payload.other_prompt_purposes = otherPurposes;
        }

        [
            "perceived_productivity",
            "workload_pressure",
            "follow_up_prompt_behaviour"
        ].forEach(function (field) {
            var value =
                document.getElementById(field).value.trim();

            if (value) {
                payload[field] = value;
            }
        });

        var promptDetail =
            document.getElementById("prompt_detail").value;

        if (promptDetail) {
            payload.prompt_detail = parseInt(promptDetail, 10);
        }

        var sessions =
            document.getElementById("ai_sessions").value.trim();
        if (sessions) {
            payload.ai_sessions = parseInt(sessions, 10);
        }

        return payload;

    }


    function renderSummary(
        validatedRecord
    ) {

        if (!summaryBody) {

            return;

        }


        summaryBody.innerHTML = "";


        Object.keys(FIELD_LABELS)
            .forEach(
                function (key) {

                    if (key === "participant_reference") {
                        return;
                    }

                    if (
                        validatedRecord[key] !==
                            undefined &&

                        validatedRecord[key] !==
                            null
                    ) {

                        var tr =
                            document.createElement(
                                "tr"
                            );


                        var th =
                            document.createElement(
                                "td"
                            );


                        th.textContent =
                            FIELD_LABELS[key];


                        var td =
                            document.createElement(
                                "td"
                            );


                        td.textContent =
                            String(
                                validatedRecord[key]
                            );


                        tr.appendChild(th);

                        tr.appendChild(td);

                        summaryBody.appendChild(tr);

                    }

                }
            );

    }


    function showSuccess(data, skipScroll) {

        if (!previewSection) {

            return;

        }


        previewSection.removeAttribute(
            "hidden"
        );


        if (successBlock) {

            successBlock.removeAttribute(
                "hidden"
            );

        }


        if (errorBlock) {

            errorBlock.setAttribute(
                "hidden",
                ""
            );

        }


        if (data.validated_record) {

            renderSummary(
                data.validated_record
            );

        }


        if (!skipScroll) {
            previewSection.scrollIntoView({
                behavior: "smooth",
                block: "start"
            });
            var confirmation = successBlock &&
                successBlock.querySelector(".validation-success-banner");
            if (confirmation) {
                confirmation.setAttribute("tabindex", "-1");
                confirmation.focus({preventScroll: true});
            }
        }

    }


    function showErrors(errors) {

        if (!previewSection) {

            return;

        }


        previewSection.removeAttribute(
            "hidden"
        );


        if (errorBlock) {

            errorBlock.removeAttribute(
                "hidden"
            );

        }


        if (successBlock) {

            successBlock.setAttribute(
                "hidden",
                ""
            );

        }


        if (errorList) {

            errorList.innerHTML = "";


            errors.forEach(
                function (msg) {

                    var li =
                        document.createElement(
                            "li"
                        );


                    li.textContent = msg;


                    errorList.appendChild(li);

                }
            );

        }


        previewSection.scrollIntoView({

            behavior: "smooth",

            block: "start"

        });

    }


    /* ============================================================
       PART 4 — WEEKLY RECORD FORM SUBMISSION
       ============================================================ */

    document.querySelectorAll("[data-checkin-next]").forEach(
        function (button) {
            button.addEventListener("click", function () {
                if (!validateCheckinStep(activeCheckinStep)) {
                    var activeFieldset = document.querySelector(
                        '[data-checkin-step="' + activeCheckinStep + '"]'
                    );
                    var firstError = activeFieldset &&
                        activeFieldset.querySelector(".input--error");
                    if (firstError) {
                        firstError.focus();
                    }
                    return;
                }
                showCheckinStep(activeCheckinStep + 1, true);
            });
        }
    );

    document.querySelectorAll("[data-checkin-prev]").forEach(
        function (button) {
            button.addEventListener("click", function () {
                showCheckinStep(activeCheckinStep - 1, true);
            });
        }
    );

    showCheckinStep(1, false);

    if (form) {

        form.addEventListener(
            "submit",
            function (e) {

                e.preventDefault();


                if (!clientValidate()) {

                    var firstErr =
                        form.querySelector(
                            ".input--error"
                        );


                    if (firstErr) {
                        var invalidStep = firstErr.closest(
                            "[data-checkin-step]"
                        );
                        if (invalidStep) {
                            showCheckinStep(
                                Number(invalidStep.dataset.checkinStep),
                                false
                            );
                        }

                        firstErr.focus();

                    }


                    return;

                }


                var payload =
                    buildPayload();

                var savedRecords;
                try {
                    savedRecords = readUserRecords();
                } catch (error) {
                    showErrors([
                        "Saved user data could not be read. Clear the browser-saved user data before submitting a new record."
                    ]);
                    console.error("Could not read user-entered records:", error);
                    return;
                }

                var duplicate =
                    savedRecords.some(function (record) {
                        return String(record.participant_reference) ===
                                String(payload.participant_reference) &&
                            String(record.study_week) ===
                                String(payload.study_week);
                    });

                if (
                    duplicate &&
                    !window.confirm(
                        "A record for this participant and week already exists in this browser. Replace that saved entry?"
                    )
                ) {
                    showErrors([
                        "The existing participant-week record was kept unchanged."
                    ]);
                    return;
                }

                if (submitBtn) {

                    submitBtn.disabled =
                        true;

                    submitBtn.textContent =
                        "Checking and analyzing...";

                }


                fetch(
                    VALIDATE_URL,
                    {

                        method: "POST",

                        headers: {
                            "Content-Type":
                                "application/json"
                        },

                        body:
                            JSON.stringify(
                                payload
                            )

                    }
                )

                .then(
                    function (res) {

                        return res.json()
                            .then(
                                function (data) {

                                    return {
                                        ok: res.ok,
                                        data: data
                                    };

                                }
                            );

                    }
                )

                .then(
                    function (result) {

                        if (result.ok) {

                            try {
                                saveUserRecord(result.data.validated_record);
                            } catch (error) {
                                showErrors([
                                    "The record passed validation, but could not be saved in this browser. Check browser storage settings and try again."
                                ]);
                                console.error("Could not save user-entered record:", error);
                                return;
                            }

                            showSuccess(result.data);
                            renderUserDashboard(
                                result.data.validated_record.participant_reference
                            );

                        }

                        else {

                            var errors =
                                (
                                    result.data &&
                                    result.data.errors
                                )
                                    ? result.data.errors
                                    : [
                                        "Validation failed."
                                    ];


                            showErrors(
                                errors
                            );

                        }

                    }
                )

                .catch(
                    function () {

                        showErrors(
                            [
                                "Could not reach the validation service. Please check your network connection."
                            ]
                        );

                    }
                )

                .finally(
                    function () {

                        if (submitBtn) {

                            submitBtn.disabled =
                                false;

                            submitBtn.textContent =
                                "Save weekly check-in";

                        }

                    }
                );

            }
        );

    }


    /* ============================================================
       PART 5 — WEEKLY RECORD FORM RESET
       ============================================================ */

    if (resetBtn && form) {

        resetBtn.addEventListener(
            "click",
            function () {

                form.reset();

                clearAllErrors();
                showCheckinStep(1, false);


                if (previewSection) {

                    previewSection.setAttribute(
                        "hidden",
                        ""
                    );

                }


                if (successBlock) {

                    successBlock.setAttribute(
                        "hidden",
                        ""
                    );

                }


                if (errorBlock) {

                    errorBlock.setAttribute(
                        "hidden",
                        ""
                    );

                }

            }
        );

    }


    if (clearUserDataBtn) {
        clearUserDataBtn.addEventListener("click", function () {
            if (!window.confirm(
                "Clear all weekly records and recommendation tracking entered in this browser? Imported-dataset charts will not be affected."
            )) {
                return;
            }

            try {
                window.localStorage.removeItem(USER_RECORDS_KEY);
                window.localStorage.removeItem(RECOMMENDATION_TRACKING_KEY);
                renderUserDashboard();
                if (
                    recommendationUsefulnessSummary &&
                    recommendationBehaviorSummary
                ) {
                    recommendationUsefulnessSummary.replaceChildren();
                    recommendationBehaviorSummary.replaceChildren();
                    appendText(
                        recommendationUsefulnessSummary,
                        "p",
                        "c3-data-note",
                        "Recommendation tracking will begin when a recommendation is shown."
                    );
                }
                if (form) {
                    form.reset();
                    clearAllErrors();
                    showCheckinStep(1, false);
                }
                if (studentProfileCodeInput) {
                    studentProfileCodeInput.value = "";
                }
                if (previewSection) {
                    previewSection.setAttribute("hidden", "");
                }
            } catch (error) {
                userDataStatus.textContent =
                    "User-entered data could not be cleared from this browser.";
                userDataStatus.classList.add("is-error");
                console.error("Could not clear user-entered records:", error);
            }
        });
    }

    if (loadSavedProfileButton) {
        loadSavedProfileButton.addEventListener("click", function () {
            renderUserDashboard();
        });
    }

    if (nextWeekCheckinButton) {
        nextWeekCheckinButton.addEventListener("click", function () {
            var records;
            try {
                records = readUserRecords();
            } catch (error) {
                userDataStatus.textContent =
                    "Saved user data could not be read. Clear it before starting another check-in.";
                userDataStatus.classList.add("is-error");
                console.error("Could not read check-ins for next-week entry:", error);
                return;
            }
            var participantRecords = records.filter(function (record) {
                return String(record.participant_reference) ===
                    String(activeUserParticipant);
            });
            var codeInput =
                document.getElementById("participant_reference");
            var weekInput =
                document.getElementById("study_week");
            if (codeInput) {
                codeInput.value = activeUserParticipant ||
                    (studentProfileCodeInput
                        ? studentProfileCodeInput.value.trim()
                        : "");
            }
            if (weekInput) {
                var existingWeeks = new Set(
                    participantRecords.map(weekNumber)
                );
                var nextWeek = [1, 2, 3, 4, 5, 6].find(
                    function (week) {
                        return !existingWeeks.has(week);
                    }
                );
                if (nextWeek !== undefined) {
                    weekInput.value = "Week " + nextWeek;
                }
            }
            showCheckinStep(1, false);
            if (form) {
                form.scrollIntoView({behavior: "smooth", block: "start"});
            }
            if (weekInput) {
                weekInput.focus({preventScroll: true});
            }
        });
    }

    if (studentGoalSelect && studentGoalStatus) {
        studentGoalSelect.addEventListener("change", function () {
            studentGoalStatus.textContent = studentGoalSelect.value
                ? "Selected as a personal focus for next week. This choice is not saved or sent."
                : "Your selection is a personal prompt and is not saved or sent.";
        });
    }


    /* ============================================================
       PART 6 — COMPONENT 3 SUMMARY
       ============================================================ */

    async function loadComponent3Summary() {

        try {

            var response =
                await fetch(
                    "/api/component3/summary"
                );


            if (!response.ok) {

                throw new Error(
                    "Summary API returned " +
                    response.status
                );

            }


            var data =
                await response.json();


            var participants =
                document.getElementById(
                    "c3-participants"
                );

            var repeatedParticipants =
                document.getElementById(
                    "c3-repeated-participants"
                );


            var weeks =
                document.getElementById(
                    "c3-weeks"
                );


            var records =
                document.getElementById(
                    "c3-records"
                );


            var status =
                document.getElementById(
                    "c3-analysis-status"
                );


            if (participants) {

                participants.textContent =
                    data.participants ??
                    0;

            }

            if (repeatedParticipants) {

                repeatedParticipants.textContent =
                    data.repeated_participants ??
                    0;

            }


            if (weeks) {

                weeks.textContent =
                    data.weeks ??
                    0;

            }


            if (records) {

                records.textContent =
                    data.records ??
                    0;

            }


            if (status) {

                status.textContent =
                    data.trend_analysis_available
                        ? "Repeat-week comparisons available"
                        : "Baseline only — awaiting repeat weeks";

            }

        }

        catch (error) {

            console.error(
                "Component 3 summary error:",
                error
            );

        }

    }


    async function loadModelStatus() {
        var status = document.getElementById("c3-model-status");
        var dataAnalysisState = document.getElementById(
            "c3-data-analysis-state"
        );
        var modelState = document.getElementById("c3-ml-model-state");
        var futureUserState = document.getElementById(
            "c3-future-user-state"
        );
        if (!status) {
            return;
        }

        try {
            var response = await fetch("/api/component3/model/status");
            if (!response.ok) {
                throw new Error("Model status API returned " + response.status);
            }
            var data = await response.json();
            status.textContent =
                data.readiness_message || data.message ||
                "Research model readiness is not available.";
            status.dataset.modelAvailable = String(
                data.model_available === true
            );
            status.dataset.dataAnalysisAvailable = String(
                data.data_analysis_available === true
            );
            if (dataAnalysisState) {
                var weekCount = Number(data.valid_observed_week_count) || 0;
                dataAnalysisState.textContent =
                    data.data_analysis_available === true
                        ? "Available (" + weekCount +
                            " valid observed week(s))"
                        : "Pending: no valid observed research weeks";
            }
            if (modelState) {
                modelState.textContent = data.model_available === true
                    ? "Ready: validation requirements passed"
                    : "Pending: validated research model unavailable";
            }
            if (futureUserState) {
                futureUserState.textContent =
                    data.model_available === true
                        ? "Model-backed predictions enabled"
                        : "Descriptive check-ins only; predictions disabled";
            }
        } catch (error) {
            status.textContent = "Research model readiness could not be loaded.";
            status.classList.add("is-error");
            if (dataAnalysisState) {
                dataAnalysisState.textContent = "Status unavailable";
            }
            if (modelState) {
                modelState.textContent = "Status unavailable";
            }
            if (futureUserState) {
                futureUserState.textContent = "Predictions remain disabled";
            }
            console.error("Component 3 model status error:", error);
        }
    }


    /* ============================================================
       PART 7 — AI STUDY SHARE CHART
       ============================================================ */

    async function loadStudyShareChart() {

        try {

            var canvas =
                document.getElementById(
                    "studyShareChart"
                );

            var status =
                document.getElementById(
                    "studyShareChartStatus"
                );

            if (!canvas) {

                return;

            }


            var response =
                await fetch(
                    "/api/component3/study-share"
                );


            if (!response.ok) {

                throw new Error(
                    "Study share API returned " +
                    response.status
                );

            }


            var data =
                await response.json();

            if (!Array.isArray(data) || data.length === 0) {

                if (status) {

                    status.textContent =
                        "Study-share data is not yet available because no records contain valid study-hour totals.";

                }

                return;

            }


            var labels =
                data.map(
                    function (item) {

                        return (
                            "Week " +
                            item.study_week
                        );

                    }
                );


            var aiShare =
                data.map(
                    function (item) {

                        return item.ai_study_share;

                    }
                );


            var independentShare =
                data.map(
                    function (item) {

                        return item.independent_study_share;

                    }
                );

            if (status) {

                status.textContent =
                    "Lines are weighted by reported study hours. Tooltips also compare the participant-level median and show sample sizes.";

            }


            new Chart(
                canvas,
                {

                    type: "line",

                    data: {

                        labels: labels,

                        datasets: [

                            {

                                label:
                                    "AI Study Share (%)",

                                data:
                                    aiShare,

                                borderColor:
                                    "#2563eb",

                                backgroundColor:
                                    "rgba(37, 99, 235, 0.12)",

                                pointBackgroundColor:
                                    "#2563eb",

                                pointBorderColor:
                                    "#ffffff",

                                pointBorderWidth:
                                    2,

                                pointRadius:
                                    5,

                                pointHoverRadius:
                                    7,

                                borderWidth:
                                    3,

                                tension:
                                    0.3

                            },

                            {

                                label:
                                    "Independent Study Share (%)",

                                data:
                                    independentShare,

                                borderColor:
                                    "#7c3aed",

                                backgroundColor:
                                    "rgba(124, 58, 237, 0.12)",

                                pointBackgroundColor:
                                    "#7c3aed",

                                pointBorderColor:
                                    "#ffffff",

                                pointBorderWidth:
                                    2,

                                pointRadius:
                                    5,

                                pointHoverRadius:
                                    7,

                                borderWidth:
                                    3,

                                tension:
                                    0.3

                            }

                        ]

                    },

                    options: {

                        responsive: true,

                        maintainAspectRatio: false,

                        interaction: {

                            intersect: false,

                            mode: "index"

                        },

                        plugins: {

                            legend: {

                                position: "top",

                                labels: {

                                    usePointStyle: true,

                                    boxWidth: 9,

                                    boxHeight: 9,

                                    padding: 18,

                                    color: "#344054",

                                    font: {

                                        size: 12,

                                        weight: "600"

                                    }

                                }

                            },

                            tooltip: {

                                callbacks: {

                                    afterBody: function (items) {

                                        var item =
                                            data[items[0].dataIndex];

                                        return [
                                            "Valid records: " + item.records,
                                            "Participants: " + item.participants,
                                            "Median participant AI share: " +
                                                Number(item.median_participant_ai_study_share).toFixed(1) + "%",
                                            "Median participant independent share: " +
                                                Number(item.median_participant_independent_study_share).toFixed(1) + "%",
                                            "Reported study hours: " +
                                                Number(item.total_study_hours).toFixed(1)
                                        ];

                                    }

                                }

                            }

                        },

                        scales: {

                            y: {

                                beginAtZero: true,

                                max: 100,

                                grid: {

                                    color: "rgba(148, 163, 184, 0.2)"

                                },

                                ticks: {

                                    color: "#667085",

                                    font: {

                                        size: 11

                                    },

                                    callback: function (value) {

                                        return value + "%";

                                    }

                                },

                                title: {

                                    display: true,

                                    text:
                                        "Study Share (%)"

                                }

                            },

                            x: {

                                grid: {

                                    display: false

                                },

                                ticks: {

                                    color: "#475467",

                                    font: {

                                        size: 11,

                                        weight: "600"

                                    }

                                },

                                title: {

                                    display: true,

                                    text:
                                        "Study Week"

                                }

                            }

                        }

                    }

                }
            );

        }

        catch (error) {

            var status =
                document.getElementById(
                    "studyShareChartStatus"
                );

            if (status) {

                status.textContent =
                    "Study-share data could not be loaded. Please check the dataset and refresh the page.";

                status.classList.add("is-error");

            }

            console.error(
                "Study share chart error:",
                error
            );

        }

    }


    /* ============================================================
       PART 8 — WEEKLY PROMPT FREQUENCY CHART
       ============================================================ */

    async function loadPromptPurposeChart() {

        var canvas =
            document.getElementById(
                "promptPurposeChart"
            );

        var status =
            document.getElementById(
                "promptPurposeChartStatus"
            );

        if (!canvas || !status) {

            return;

        }

        try {

            var response =
                await fetch(
                    "/api/component3/prompt-purposes"
                );

            if (!response.ok) {

                throw new Error(
                    "Prompt-purpose API returned " +
                    response.status
                );

            }

            var rows =
                await response.json();

            if (!Array.isArray(rows)) {

                throw new Error(
                    "Prompt-purpose API returned an invalid dataset."
                );

            }

            if (rows.length === 0) {

                status.textContent =
                    "No prompt-purpose data is available in the processed dataset yet.";

                return;

            }

            var weeks = [];
            var categories = [];
            var purposeByWeek = {};
            var purposeWeekTotals = {};

            rows.forEach(
                function (row) {

                    var week =
                        Number(row.study_week);

                    var category =
                        String(row.prompt_purpose || "").trim();

                    if (!Number.isFinite(week) || !category) {

                        return;

                    }

                    if (weeks.indexOf(week) === -1) {

                        weeks.push(week);

                    }

                    if (categories.indexOf(category) === -1) {

                        categories.push(category);

                    }

                    var weekKey =
                        String(week);

                    if (!purposeByWeek[weekKey]) {

                        purposeByWeek[weekKey] = {};

                    }

                    purposeByWeek[weekKey][category] = row;
                    purposeWeekTotals[weekKey] =
                        Number(row.valid_records) || 0;

                }
            );

            weeks.sort(
                function (left, right) {

                    return left - right;

                }
            );

            categories.sort();

            if (weeks.length === 0 || categories.length === 0) {

                status.textContent =
                    "The processed dataset contains no valid weekly prompt-purpose records.";

                return;

            }

            var palette = [
                "#2563eb",
                "#7c3aed",
                "#0f766e",
                "#d97706",
                "#db2777",
                "#4f46e5",
                "#64748b"
            ];

            var datasets =
                categories.map(
                    function (category, index) {

                        return {

                            label: category,

                            data: weeks.map(
                                function (week) {

                                    var item =
                                        purposeByWeek[String(week)][category];

                                    return item
                                        ? Number(item.percentage)
                                        : 0;

                                }
                            ),

                            backgroundColor:
                                palette[index % palette.length],

                            borderRadius: 4,

                            maxBarThickness: 52

                        };

                    }
                );

            new Chart(
                canvas,
                {

                    type: "bar",

                    data: {

                        labels: weeks.map(
                            function (week) {

                                return "Week " + week;

                            }
                        ),

                        datasets: datasets

                    },

                    options: {

                        responsive: true,

                        maintainAspectRatio: false,

                        interaction: {

                            intersect: false,

                            mode: "index"

                        },

                        plugins: {

                            legend: {

                                position: "bottom",

                                labels: {

                                    usePointStyle: true,

                                    boxWidth: 9,

                                    boxHeight: 9,

                                    padding: 14,

                                    color: "#344054",

                                    font: {

                                        size: 11

                                    }

                                }

                            },

                            tooltip: {

                                callbacks: {

                                    label: function (context) {

                                        var weekKey =
                                            String(weeks[context.dataIndex]);
                                        var item =
                                            purposeByWeek[weekKey][
                                                context.dataset.label
                                            ];

                                        return (
                                            context.dataset.label +
                                            ": " +
                                            Number(context.parsed.y).toFixed(1) +
                                            "% (" +
                                            (item ? item.count : 0) +
                                            " of " +
                                            purposeWeekTotals[weekKey] +
                                            " records)"
                                        );

                                    }

                                }

                            }

                        },

                        scales: {

                            x: {

                                stacked: false,

                                grid: {

                                    display: false

                                },

                                ticks: {

                                    color: "#475467",

                                    font: {

                                        size: 11,

                                        weight: "600"

                                    }

                                },

                                title: {

                                    display: true,

                                    text: "Study Week",

                                    color: "#475467"

                                }

                            },

                            y: {

                                stacked: false,

                                beginAtZero: true,

                                ticks: {

                                    precision: 0,

                                    color: "#667085"

                                },

                                grid: {

                                    color: "rgba(148, 163, 184, 0.2)"

                                },

                                title: {

                                    display: true,

                                    text: "Share of valid-purpose records (%)",

                                    color: "#475467"

                                }

                            }

                        }

                    }

                }
            );

            status.textContent =
                "Showing " +
                weeks.length +
                " study week" +
                (weeks.length === 1 ? "" : "s") +
                " from the processed dataset. Category percentages can sum above 100% because responses overlap.";

        }

        catch (error) {

            status.textContent =
                "Prompt-purpose data could not be loaded. Please check the dataset and try refreshing the page.";

            status.classList.add("is-error");

            console.error(
                "Prompt-purpose chart error:",
                error
            );

        }

    }


    async function loadPromptFrequencyChart() {

        try {

            var canvas =
                document.getElementById(
                    "promptFrequencyChart"
                );


            if (!canvas) {

                return;

            }


            var response =
                await fetch(
                    "/api/component3/prompt-frequency"
                );


            if (!response.ok) {

                throw new Error(
                    "Prompt frequency API returned " +
                    response.status
                );

            }


            var data =
                await response.json();

            var status =
                document.getElementById(
                    "promptFrequencyChartStatus"
                );

            if (!Array.isArray(data) || data.length === 0) {

                if (status) {

                    status.textContent =
                        "Prompt-frequency data is not yet available in the processed dataset.";

                }

                return;

            }


            var labels =
                data.map(
                    function (item) {

                        return (
                            "Week " +
                            item.study_week
                        );

                    }
                );


            var values =
                data.map(
                    function (item) {

                        return item.average_prompts;

                    }
                );

            if (status) {

                status.textContent =
                    "Bars show average prompts per weekly record. Total prompts and sample sizes are available in each tooltip.";

            }


            new Chart(
                canvas,
                {

                    type: "bar",

                    data: {

                        labels: labels,

                        datasets: [

                            {

                                label:
                                    "Average Prompts per Record",

                                data:
                                    values,

                                backgroundColor:
                                    "rgba(37, 99, 235, 0.72)",

                                hoverBackgroundColor:
                                    "#1d4ed8",

                                borderColor:
                                    "#2563eb",

                                borderWidth:
                                    1,

                                borderRadius:
                                    6,

                                maxBarThickness:
                                    56

                            }

                        ]

                    },

                    options: {

                        responsive: true,

                        maintainAspectRatio: false,

                        plugins: {

                            legend: {

                                position: "top",

                                labels: {

                                    usePointStyle: true,

                                    boxWidth: 9,

                                    boxHeight: 9,

                                    padding: 18,

                                    color: "#344054",

                                    font: {

                                        size: 12,

                                        weight: "600"

                                    }

                                }

                            },

                            tooltip: {

                                callbacks: {

                                    label: function (context) {

                                        return (
                                            "Average: " +
                                            Number(context.parsed.y).toFixed(1) +
                                            " prompts per record"
                                        );

                                    },

                                    afterBody: function (items) {

                                        var item =
                                            data[items[0].dataIndex];

                                        if (item.records === 0) {
                                            return [
                                                "No valid prompt-count responses",
                                                "Records: 0",
                                                "Participants: 0"
                                            ];
                                        }

                                        return [
                                            "Total prompts: " + item.total_prompts,
                                            "Records: " + item.records,
                                            "Participants: " + item.participants
                                        ];

                                    }

                                }

                            }

                        },

                        scales: {

                            y: {

                                beginAtZero: true,

                                grid: {

                                    color: "rgba(148, 163, 184, 0.2)"

                                },

                                ticks: {

                                    color: "#667085",

                                    precision: 0,

                                    font: {

                                        size: 11

                                    }

                                },

                                title: {

                                    display: true,

                                    text:
                                        "Average prompts per record"

                                }

                            },

                            x: {

                                grid: {

                                    display: false

                                },

                                ticks: {

                                    color: "#475467",

                                    font: {

                                        size: 11,

                                        weight: "600"

                                    }

                                },

                                title: {

                                    display: true,

                                    text:
                                        "Study Week"

                                }

                            }

                        }

                    }

                }
            );

        }

        catch (error) {

            var status =
                document.getElementById(
                    "promptFrequencyChartStatus"
                );

            if (status) {

                status.textContent =
                    "Prompt-frequency data could not be loaded. Please check the dataset and refresh the page.";

                status.classList.add("is-error");

            }

            console.error(
                "Prompt chart error:",
                error
            );

        }

    }


    /* ============================================================
       PART 9 — STUDY PATTERN SHIFT CHART
       ============================================================ */

    async function loadStudyShiftChart() {

        try {

            var canvas =
                document.getElementById(
                    "studyShiftChart"
                );

            var status =
                document.getElementById(
                    "studyShiftChartStatus"
                );


            if (!canvas) {

                return;

            }


            var response =
                await fetch(
                    "/api/component3/study-shift"
                );


            if (!response.ok) {

                throw new Error(
                    "Study shift API returned " +
                    response.status
                );

            }


            var data =
                await response.json();

            if (!Array.isArray(data) || data.length === 0) {

                if (status) {

                    status.textContent =
                        "Study pattern shift is not yet available. At least two study weeks for the same participant are required.";

                }

                return;

            }

            if (status) {

                status.textContent =
                    "Showing matched-participant comparisons with the previous available observation. Labels identify both weeks; sample sizes are shown in tooltips.";

            }


            var labels =
                data.map(
                    function (item) {

                        return (
                            "Week " + item.study_week +
                            " vs Week " + item.previous_study_week
                        );

                    }
                );


            var values =
                data.map(
                    function (item) {

                        return item.average_shift;

                    }
                );


            new Chart(
                canvas,
                {

                    type: "line",

                    data: {

                        labels: labels,

                        datasets: [

                            {

                                label:
                                    "Average Study Pattern Shift",

                                data:
                                    values,

                                borderColor:
                                    "#7c3aed",

                                backgroundColor:
                                    "rgba(124, 58, 237, 0.12)",

                                pointBackgroundColor:
                                    "#7c3aed",

                                pointBorderColor:
                                    "#ffffff",

                                pointBorderWidth:
                                    2,

                                pointRadius:
                                    5,

                                pointHoverRadius:
                                    7,

                                borderWidth:
                                    3,

                                tension:
                                    0.3,

                                fill:
                                    true

                            }

                        ]

                    },

                    options: {

                        responsive: true,

                        maintainAspectRatio: false,

                        interaction: {

                            intersect: false,

                            mode: "index"

                        },

                        plugins: {

                            legend: {

                                position: "top",

                                labels: {

                                    usePointStyle: true,

                                    boxWidth: 9,

                                    boxHeight: 9,

                                    padding: 18,

                                    color: "#344054",

                                    font: {

                                        size: 12,

                                        weight: "600"

                                    }

                                },

                                tooltip: {

                                    callbacks: {

                                        label: function (context) {

                                            return (
                                                "Average shift: " +
                                                Number(context.parsed.y).toFixed(1) +
                                                " percentage points"
                                            );

                                        },

                                        afterBody: function (items) {

                                            var item =
                                                data[items[0].dataIndex];

                                            return [
                                                "Comparisons: " + item.records,
                                                "Participants: " + item.participants,
                                                "Compared with previous available observation: Week " +
                                                    item.previous_study_week,
                                                "Median shift: " +
                                                    Number(item.median_shift).toFixed(1) +
                                                    " percentage points"
                                            ];

                                        }

                                    }

                                }

                            }

                        },

                        scales: {

                            y: {

                                beginAtZero: true,

                                grid: {

                                    color: "rgba(148, 163, 184, 0.2)"

                                },

                                ticks: {

                                    color: "#667085",

                                    font: {

                                        size: 11

                                    }

                                },

                                title: {

                                    display: true,

                                    text:
                                        "Average Study Pattern Shift"

                                }

                            },

                            x: {

                                grid: {

                                    display: false

                                },

                                ticks: {

                                    color: "#475467",

                                    font: {

                                        size: 11,

                                        weight: "600"

                                    }

                                },

                                title: {

                                    display: true,

                                    text:
                                        "Study Week"

                                }

                            }

                        }

                    }

                }
            );

        }

        catch (error) {

            var status =
                document.getElementById(
                    "studyShiftChartStatus"
                );

            if (status) {

                status.textContent =
                    "Study-shift data could not be loaded. Please check the dataset and refresh the page.";

                status.classList.add("is-error");

            }

            console.error(
                "Study shift chart error:",
                error
            );

        }

    }

    async function loadStudyMethodsChart() {

        var canvas = document.getElementById("studyMethodsChart");
        var status = document.getElementById("studyMethodsChartStatus");

        if (!canvas || !status) {
            return;
        }

        try {
            var response = await fetch("/api/component3/study-methods");
            if (!response.ok) {
                throw new Error("Study-method API returned " + response.status);
            }

            var rows = await response.json();
            if (!Array.isArray(rows) || rows.length === 0) {
                status.textContent = "Study-method data is not yet available.";
                return;
            }

            var weeks = Array.from(new Set(rows.map(function (row) {
                return Number(row.study_week);
            }))).sort(function (a, b) { return a - b; });
            var methods = Array.from(new Set(rows.map(function (row) {
                return row.study_method;
            }))).sort();
            var validRecordsByWeek = {};
            rows.forEach(function (row) {
                validRecordsByWeek[String(row.study_week)] =
                    Number(row.valid_records) || 0;
            });
            var palette = ["#2563eb", "#7c3aed", "#0f766e", "#d97706", "#db2777", "#4f46e5", "#64748b", "#0891b2", "#65a30d"];
            var datasets = methods.map(function (method, index) {
                return {
                    label: method,
                    data: weeks.map(function (week) {
                        var item = rows.find(function (row) {
                            return Number(row.study_week) === week && row.study_method === method;
                        });
                        return item ? item.percentage : 0;
                    }),
                    records: weeks.map(function (week) {
                        var item = rows.find(function (row) {
                            return Number(row.study_week) === week && row.study_method === method;
                        });
                        return item ? item.records : 0;
                    }),
                    validRecords: weeks.map(function (week) {
                        var item = rows.find(function (row) {
                            return Number(row.study_week) === week && row.study_method === method;
                        });
                        return item ? item.valid_records : 0;
                    }),
                    backgroundColor: palette[index % palette.length],
                    borderRadius: 4,
                    maxBarThickness: 46
                };
            });

            new Chart(canvas, {
                type: "bar",
                data: {
                    labels: weeks.map(function (week) { return "Week " + week; }),
                    datasets: datasets
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    interaction: { intersect: false, mode: "index" },
                    plugins: {
                        tooltip: {
                            callbacks: {
                                label: function (context) {
                                    var item = rows.find(function (row) {
                                        return Number(row.study_week) === weeks[context.dataIndex]
                                            && row.study_method === context.dataset.label;
                                    });
                                    return context.dataset.label + ": "
                                        + Number(context.parsed.y).toFixed(1) + "% ("
                                        + (item ? item.records : 0) + " of "
                                        + (validRecordsByWeek[
                                            String(weeks[context.dataIndex])
                                        ] || 0) + " records)";
                                }
                            }
                        }
                    },
                    scales: {
                        x: { grid: { display: false }, title: { display: true, text: "Study Week" } },
                        y: {
                            beginAtZero: true,
                            ticks: { precision: 0 },
                            title: { display: true, text: "Share of records reporting method (%)" }
                        }
                    }
                }
            });

            status.textContent = "Method percentages use valid method responses and may sum above 100% because participants may report multiple methods.";
        } catch (error) {
            status.textContent = "Study-method data could not be loaded. Please refresh the page.";
            status.classList.add("is-error");
            console.error("Study-method chart error:", error);
        }
    }

    async function loadProductivityChart() {

        var canvas = document.getElementById("productivityChart");
        var status = document.getElementById("productivityChartStatus");

        if (!canvas || !status) {
            return;
        }

        try {
            var response = await fetch("/api/component3/productivity");
            if (!response.ok) {
                throw new Error("Productivity API returned " + response.status);
            }

            var rows = await response.json();
            if (!Array.isArray(rows) || rows.length === 0) {
                status.textContent = "Perceived-productivity data is not yet available.";
                return;
            }

            var weeks = Array.from(new Set(rows.map(function (row) {
                return Number(row.study_week);
            }))).sort(function (a, b) { return a - b; });
            var ratings = [
                "Very unproductive",
                "Somewhat unproductive",
                "Neutral",
                "Somewhat productive",
                "Very productive"
            ];
            var palette = ["#b42318", "#f79009", "#98a2b3", "#12b76a", "#039855"];
            var datasets = ratings.map(function (rating, index) {
                return {
                    label: rating,
                    data: weeks.map(function (week) {
                        var item = rows.find(function (row) {
                            return Number(row.study_week) === week
                                && row.perceived_productivity === rating;
                        });
                        return item ? item.percentage : 0;
                    }),
                    records: weeks.map(function (week) {
                        var item = rows.find(function (row) {
                            return Number(row.study_week) === week
                                && row.perceived_productivity === rating;
                        });
                        return item ? item.records : 0;
                    }),
                    backgroundColor: palette[index]
                };
            });

            new Chart(canvas, {
                type: "bar",
                data: {
                    labels: weeks.map(function (week) { return "Week " + week; }),
                    datasets: datasets
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    interaction: { intersect: false, mode: "index" },
                    plugins: {
                        tooltip: {
                            callbacks: {
                                label: function (context) {
                                    return context.dataset.label + ": "
                                        + Number(context.parsed.y).toFixed(1) + "% ("
                                        + context.dataset.records[context.dataIndex] + " records)";
                                }
                            }
                        }
                    },
                    scales: {
                        x: { stacked: true, grid: { display: false }, title: { display: true, text: "Study Week" } },
                        y: {
                            stacked: true,
                            beginAtZero: true,
                            max: 100,
                            ticks: { callback: function (value) { return value + "%"; } },
                            title: { display: true, text: "Share of valid weekly ratings" }
                        }
                    }
                }
            });

            status.textContent = "Each week is normalised to the respondents who provided a productivity rating.";
        } catch (error) {
            status.textContent = "Perceived-productivity data could not be loaded. Please refresh the page.";
            status.classList.add("is-error");
            console.error("Productivity chart error:", error);
        }
    }

    async function loadPromptDetailChart() {

        var canvas = document.getElementById("promptDetailChart");
        var status = document.getElementById("promptDetailChartStatus");

        if (!canvas || !status) {
            return;
        }

        try {
            var response = await fetch("/api/component3/prompt-detail");
            if (!response.ok) {
                throw new Error("Prompt-detail API returned " + response.status);
            }

            var rows = await response.json();
            if (!Array.isArray(rows) || rows.length === 0) {
                status.textContent = "Prompt-detail ratings are not yet available.";
                return;
            }

            new Chart(canvas, {
                type: "line",
                data: {
                    labels: rows.map(function (row) { return "Week " + row.study_week; }),
                    datasets: [{
                        label: "Average self-reported detail rating",
                        data: rows.map(function (row) { return row.average_prompt_detail; }),
                        borderColor: "#0f766e",
                        backgroundColor: "rgba(15, 118, 110, 0.12)",
                        pointBackgroundColor: "#0f766e",
                        pointRadius: 5,
                        borderWidth: 3,
                        tension: 0.25,
                        fill: true
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        tooltip: {
                            callbacks: {
                                afterBody: function (items) {
                                    var row = rows[items[0].dataIndex];
                                    return ["Rated records: " + row.records, "Participants: " + row.participants];
                                }
                            }
                        }
                    },
                    scales: {
                        y: {
                            min: 1,
                            max: 5,
                            ticks: { stepSize: 1 },
                            title: { display: true, text: "Self-reported rating (1–5)" }
                        },
                        x: { grid: { display: false }, title: { display: true, text: "Study Week" } }
                    }
                }
            });

            status.textContent = "Rating sample sizes are shown in tooltips; this is a self-report measure, not a text-derived complexity score.";
        } catch (error) {
            status.textContent = "Prompt-detail data could not be loaded. Please refresh the page.";
            status.classList.add("is-error");
            console.error("Prompt-detail chart error:", error);
        }
    }

    async function loadWorkloadComparisonCharts() {

        var status = document.getElementById("workloadComparisonChartStatus");
        var studyHoursCanvas = document.getElementById("workloadStudyHoursChart");
        var promptCountCanvas = document.getElementById("workloadPromptCountChart");

        if (!status || !studyHoursCanvas || !promptCountCanvas) {
            return;
        }

        try {
            var response = await fetch("/api/component3/workload-comparison");
            if (!response.ok) {
                throw new Error("Workload comparison API returned " + response.status);
            }

            var rows = await response.json();
            if (!Array.isArray(rows) || rows.length === 0) {
                status.textContent = "Workload comparisons are not yet available for the collected weekly records.";
                return;
            }

            var pressures = ["Low", "Moderate", "High"];
            var weeks = Array.from(new Set(rows.map(function (row) {
                return Number(row.study_week);
            }))).sort(function (a, b) { return a - b; });
            var palette = ["#2563eb", "#7c3aed", "#0f766e", "#d97706", "#db2777", "#4f46e5"];

            function drawMetric(canvas, field, title) {
                var datasets = weeks.map(function (week, index) {
                    return {
                        label: "Week " + week,
                        data: pressures.map(function (pressure) {
                            var item = rows.find(function (row) {
                                return Number(row.study_week) === week
                                    && row.workload_pressure === pressure;
                            });
                            return item && item[field] !== null ? item[field] : null;
                        }),
                        backgroundColor: palette[index % palette.length],
                        borderColor: palette[index % palette.length],
                        borderWidth: 2,
                        borderRadius: 4,
                        maxBarThickness: 48
                    };
                });

                new Chart(canvas, {
                    type: "bar",
                    data: { labels: pressures, datasets: datasets },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        interaction: { intersect: false, mode: "index" },
                        plugins: {
                            tooltip: {
                                callbacks: {
                                    afterBody: function (items) {
                                        var week = weeks[items[0].datasetIndex];
                                        var row = rows.find(function (item) {
                                            return Number(item.study_week) === week
                                                && item.workload_pressure === pressures[items[0].dataIndex];
                                        });
                                        return row
                                            ? [
                                                "Records with this measure: " +
                                                    (field === "average_prompts"
                                                        ? row.prompt_records
                                                        : row.ai_hours_records),
                                                "Participants in workload group: " + row.participants
                                            ]
                                            : [];
                                    }
                                }
                            }
                        },
                        scales: {
                            x: { grid: { display: false }, title: { display: true, text: "Self-reported workload / deadline pressure" } },
                            y: { beginAtZero: true, title: { display: true, text: title } }
                        }
                    }
                });
            }

            drawMetric(studyHoursCanvas, "average_ai_study_hours", "Average hours per record");
            drawMetric(promptCountCanvas, "average_prompts", "Average prompts per record");
            status.textContent = "Hover for sample sizes. Categories may have different participants and group sizes; interpret as descriptive, not causal.";
        } catch (error) {
            status.textContent = "Workload comparisons could not be loaded. Please refresh the page.";
            status.classList.add("is-error");
            console.error("Workload comparison chart error:", error);
        }
    }

    async function loadDataCoverage() {
        var body = document.getElementById("dataCoverageBody");
        var status = document.getElementById("dataCoverageStatus");
        if (!body) {
            return;
        }

        try {
            var response = await fetch("/api/component3/data-coverage");
            if (!response.ok) {
                throw new Error("Data coverage API returned " + response.status);
            }

            var data = await response.json();
            body.replaceChildren();
            if (!Array.isArray(data) || data.length === 0) {
                var emptyRow = document.createElement("tr");
                var emptyCell = document.createElement("td");
                emptyCell.colSpan = 5;
                emptyCell.textContent = "Weekly coverage is not available yet.";
                emptyRow.appendChild(emptyCell);
                body.appendChild(emptyRow);
                return;
            }

            data.forEach(function (item) {
                var row = document.createElement("tr");
                [
                    {
                        value: "Week " + item.study_week,
                        className: "c3-coverage-week"
                    },
                    {
                        value: item.measure,
                        className: "c3-coverage-measure"
                    },
                    {
                        value: item.usable_responses + " of " + item.weekly_records,
                        className: "c3-coverage-number"
                    },
                    {
                        value: String(item.not_available_records),
                        className: "c3-coverage-number"
                    }
                ].forEach(function (cellData) {
                    var cell = document.createElement("td");
                    cell.className = cellData.className;
                    cell.textContent = cellData.value;
                    row.appendChild(cell);
                });

                var coverageCell = document.createElement("td");
                coverageCell.className = "c3-coverage-value";
                var coverage = Math.max(
                    0,
                    Math.min(100, Number(item.coverage_percent) || 0)
                );
                var coverageBar = document.createElement("span");
                coverageBar.className = "c3-coverage-bar";
                coverageBar.setAttribute("role", "progressbar");
                coverageBar.setAttribute("aria-valuemin", "0");
                coverageBar.setAttribute("aria-valuemax", "100");
                coverageBar.setAttribute("aria-valuenow", coverage.toFixed(1));
                coverageBar.setAttribute(
                    "aria-label",
                    "Data coverage " + coverage.toFixed(1) + "%"
                );
                var coverageFill = document.createElement("span");
                coverageFill.className = "c3-coverage-bar__fill";
                coverageFill.style.width = coverage + "%";
                coverageBar.appendChild(coverageFill);
                var coverageLabel = document.createElement("strong");
                coverageLabel.textContent = coverage.toFixed(1) + "%";
                coverageCell.appendChild(coverageBar);
                coverageCell.appendChild(coverageLabel);
                row.appendChild(coverageCell);
                body.appendChild(row);
            });

            if (status) {
                status.textContent =
                    "Coverage is calculated from each week's imported records; unavailable answers are not treated as zero.";
            }
        } catch (error) {
            body.replaceChildren();
            var errorRow = document.createElement("tr");
            var errorCell = document.createElement("td");
            errorCell.colSpan = 5;
            errorCell.textContent =
                "Weekly coverage could not be loaded. Please refresh the page.";
            errorRow.appendChild(errorCell);
            body.appendChild(errorRow);
            if (status) {
                status.classList.add("is-error");
            }
            console.error("Component 3 data coverage error:", error);
        }
    }

    function clearInstructorCharts() {
        instructorCharts.forEach(function (chart) {
            chart.destroy();
        });
        instructorCharts = [];
    }


    function renderInstructorChart(canvasId, labels, datasets, type, statusText) {
        var canvas = document.getElementById(canvasId);
        if (!canvas) {
            return;
        }
        var wrapper = canvas.parentElement;
        var oldFallback = wrapper.querySelector(
            ".c3-instructor-chart-fallback"
        );
        if (oldFallback) {
            oldFallback.remove();
        }
        if (!labels.length || !window.Chart) {
            var fallback = document.createElement("p");
            fallback.className =
                "c3-instructor-chart-fallback c3-chart-status";
            fallback.textContent = !window.Chart
                ? "Chart visualization is unavailable; aggregate values remain available in the cohort summary and insights."
                : statusText;
            wrapper.appendChild(fallback);
            return;
        }
        instructorCharts.push(new Chart(canvas, {
            type: type,
            data: {
                labels: labels,
                datasets: datasets
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {position: "bottom"}
                },
                scales: type === "doughnut"
                    ? {}
                    : {
                        y: {
                            beginAtZero: true,
                            max: type === "line" ? 100 : undefined,
                            title: {
                                display: true,
                                text: type === "line"
                                    ? "Cohort percentage"
                                    : "Participants / percentage"
                            }
                        }
                    }
            }
        }));
    }


    function renderInstructorMetrics(payload) {
        var container = document.getElementById("instructorMetricCards");
        if (!container) {
            return;
        }
        container.replaceChildren();
        var latestAvailable = (payload.weekly || []).filter(function (row) {
            return row.status === "available";
        }).slice(-1)[0];
        var metrics = [
            [
                "Active students",
                payload.active_students &&
                    payload.active_students.status === "available"
                    ? payload.active_students.value
                    : "Suppressed (n < 5)"
            ],
            [
                "Weekly average AI Study Share",
                latestAvailable
                    ? formatUserMetric(
                        latestAvailable.average_ai_study_share.value,
                        "%"
                    )
                    : "Suppressed / unavailable"
            ],
            [
                "Weekly average Independent Study Share",
                latestAvailable
                    ? formatUserMetric(
                        latestAvailable.average_independent_study_share.value,
                        "%"
                    )
                    : "Suppressed / unavailable"
            ],
            [
                "Average prompt frequency",
                latestAvailable
                    ? formatUserMetric(
                        latestAvailable.average_prompt_frequency.value,
                        " prompts"
                    )
                    : "Suppressed / unavailable"
            ]
        ];
        metrics.forEach(function (metric) {
            var card = document.createElement("div");
            card.className = "c3-instructor-metric";
            appendText(card, "span", "", metric[0]);
            appendText(card, "strong", "", String(metric[1]));
            container.appendChild(card);
        });
        if (!metrics.length) {
            appendText(
                container,
                "p",
                "",
                "No aggregate metrics are available."
            );
        }
    }


    function renderInstructorDistribution(payloadKey, canvasId, payload, type) {
        var distribution = payload[payloadKey] || {};
        var categories = distribution.categories || [];
        renderInstructorChart(
            canvasId,
            categories.map(function (item) { return item.category; }),
            [{
                label: "Participants (%)",
                data: categories.map(function (item) {
                    return item.percentage;
                }),
                backgroundColor: [
                    "#6d4bb1", "#3b82f6", "#10b981", "#f59e0b",
                    "#ef6b73", "#14b8a6", "#8b5cf6", "#f97316"
                ]
            }],
            type,
            distribution.message ||
                "This cohort distribution is suppressed or unavailable."
        );
    }


    async function loadInstructorDashboard() {
        var status = document.getElementById("instructorDashboardStatus");
        var weekFilter = document.getElementById("instructorWeekFilter");
        if (!status || !weekFilter) {
            return;
        }
        var params = new URLSearchParams();
        [
            ["week", "instructorWeekFilter"],
            ["academic_year", "instructorYearFilter"],
            ["faculty", "instructorFacultyFilter"],
            ["programme", "instructorProgrammeFilter"]
        ].forEach(function (filter) {
            var control = document.getElementById(filter[1]);
            if (control && control.value) {
                params.set(filter[0], control.value);
            }
        });
        try {
            var response = await fetch(
                "/api/component3/instructor/summary" +
                    (params.toString() ? "?" + params.toString() : "")
            );
            var payload = await response.json();
            if (!response.ok) {
                throw new Error(
                    payload.message || "Instructor summary request failed."
                );
            }

            var filterOptions = payload.filters || {};
            var options = filterOptions.options || {};
            [
                ["instructorWeekFilter", "study_week"],
                ["instructorYearFilter", "academic_year"],
                ["instructorFacultyFilter", "faculty"],
                ["instructorProgrammeFilter", "programme"]
            ].forEach(function (mapping) {
                var control = document.getElementById(mapping[0]);
                if (!control) {
                    return;
                }
                var existing = control.value;
                var placeholder = control.options[0].textContent;
                control.replaceChildren();
                var first = document.createElement("option");
                first.value = "";
                first.textContent = mapping[1] === "study_week"
                    ? "All available weeks"
                    : placeholder;
                control.appendChild(first);
                (options[mapping[1]] || []).forEach(function (value) {
                    var option = document.createElement("option");
                    option.value = String(value);
                    option.textContent = mapping[1] === "study_week"
                        ? "Week " + value
                        : String(value);
                    control.appendChild(option);
                });
                if (mapping[1] !== "study_week") {
                    control.disabled = !(options[mapping[1]] || []).length;
                    if (control.disabled) {
                        control.options[0].textContent =
                            mapping[1] === "academic_year"
                                ? "Not available in current research data"
                                : "Not available in current research data";
                    }
                }
                if (existing && Array.from(control.options).some(function (option) {
                    return option.value === existing;
                })) {
                    control.value = existing;
                } else if (filterOptions.selected &&
                    filterOptions.selected[mapping[1]] !== undefined) {
                    control.value = String(
                        filterOptions.selected[mapping[1]]
                    );
                }
            });

            renderInstructorMetrics(payload);
            clearInstructorCharts();
            var weekly = payload.weekly || [];
            var chartRows = weekly.filter(function (row) {
                return row.status === "available";
            });
            renderInstructorChart(
                "instructorTrendChart",
                chartRows.map(function (row) {
                    return "Week " + row.study_week;
                }),
                [
                    {
                        label: "AI Study Share",
                        data: chartRows.map(function (row) {
                            return row.average_ai_study_share.status === "available"
                                ? row.average_ai_study_share.value
                                : null;
                        }),
                        borderColor: "#6d4bb1",
                        backgroundColor: "rgba(109, 75, 177, 0.12)",
                        tension: 0.25
                    },
                    {
                        label: "Independent Study Share",
                        data: chartRows.map(function (row) {
                            return row.average_independent_study_share.status === "available"
                                ? row.average_independent_study_share.value
                                : null;
                        }),
                        borderColor: "#10b981",
                        backgroundColor: "rgba(16, 185, 129, 0.12)",
                        tension: 0.25
                    }
                ],
                "line",
                "Weekly trend values are suppressed when fewer than five participants have valid measures."
            );
            renderInstructorChart(
                "instructorPromptFrequencyChart",
                chartRows.map(function (row) {
                    return "Week " + row.study_week;
                }),
                [{
                    label: "Average prompts per student",
                    data: chartRows.map(function (row) {
                        return row.average_prompt_frequency.status === "available"
                            ? row.average_prompt_frequency.value
                            : null;
                    }),
                    backgroundColor: "rgba(59, 130, 246, 0.72)",
                    borderColor: "#3b82f6",
                    borderWidth: 1
                }],
                "bar",
                "Prompt-frequency values are suppressed when fewer than five participants have valid measures."
            );
            var behavior = payload.behaviour_distribution || {};
            var behaviorItems = behavior.categories || [];
            renderInstructorChart(
                "instructorBehaviorChart",
                behaviorItems.map(function (item) {
                    return item.category.replace(/_/g, " ");
                }),
                [{
                    label: "Participants (%)",
                    data: behaviorItems.map(function (item) {
                        return item.percentage;
                    }),
                    backgroundColor: ["#6d4bb1", "#3b82f6", "#10b981"]
                }],
                "bar",
                behavior.message ||
                    "Behaviour distribution is suppressed until privacy thresholds are met."
            );
            renderInstructorDistribution(
                "productivity_distribution",
                "instructorProductivityChart",
                payload,
                "bar"
            );
            renderInstructorDistribution(
                "workload_distribution",
                "instructorWorkloadChart",
                payload,
                "doughnut"
            );
            renderInstructorDistribution(
                "prompt_purpose_distribution",
                "instructorPurposeChart",
                payload,
                "bar"
            );

            var insightList =
                document.getElementById("instructorKeyInsights");
            insightList.replaceChildren();
            (payload.key_insights || []).forEach(function (insight) {
                appendText(insightList, "li", "", insight);
            });
            if (filterOptions.unavailable &&
                filterOptions.unavailable.length) {
                status.textContent =
                    "Academic year, faculty, and programme filters are unavailable because those fields are not present in the current canonical research data. All statistics are aggregate-only and use a minimum group size of " +
                    payload.privacy.minimum_group_size + ".";
            } else {
                status.textContent =
                    "Cohort overview loaded using aggregate-only statistics. Minimum group size: " +
                    payload.privacy.minimum_group_size + ".";
            }
            if (payload.status === "suppressed") {
                status.textContent +=
                    " The selected cohort is below the privacy threshold; statistics are suppressed.";
            }
        } catch (error) {
            status.textContent =
                "Cohort overview could not be loaded: " + error.message;
            status.classList.add("is-error");
            console.error("Instructor Component 3 cohort overview error:", error);
        }
    }


    var researchWorkspaceLoaded = false;

    function loadResearchWorkspace() {
        if (researchWorkspaceLoaded) {
            return;
        }
        researchWorkspaceLoaded = true;
        loadComponent3Summary();
        loadModelStatus();
        loadPreliminaryModelStatus();
        loadStudyShareChart();
        loadPromptFrequencyChart();
        loadPromptPurposeChart();
        loadStudyShiftChart();
        loadStudyMethodsChart();
        loadProductivityChart();
        loadPromptDetailChart();
        loadWorkloadComparisonCharts();
        loadDataCoverage();
        loadInstructorDashboard();
    }


    /* ============================================================
       PART 10 — PAGE INITIALIZATION
       ============================================================ */

    document.addEventListener(
        "DOMContentLoaded",
        function () {

            /*
             * Load only data provided by the backend.
             * JavaScript does not calculate research findings.
             */
            var researchPanel =
                document.getElementById("researchPanel");
            if (researchPanel) {
                researchPanel.addEventListener(
                    "toggle",
                    function () {
                        if (!researchPanel.open) {
                            return;
                        }
                        loadResearchWorkspace();
                        if (
                            !window.Chart ||
                            typeof window.Chart.getChart !== "function"
                        ) {
                            return;
                        }
                        researchPanel.querySelectorAll("canvas").forEach(
                            function (canvas) {
                                var chart =
                                    window.Chart.getChart(canvas);
                                if (chart) {
                                    chart.resize();
                                }
                            }
                        );
                    }
                );
                document.querySelectorAll("[data-open-research-panel]")
                    .forEach(function (link) {
                        link.addEventListener("click", function () {
                            researchPanel.open = true;
                        });
                    });
            }

            renderUserDashboard();

            [
                "instructorWeekFilter",
                "instructorYearFilter",
                "instructorFacultyFilter",
                "instructorProgrammeFilter"
            ].forEach(function (id) {
                var control = document.getElementById(id);
                if (control) {
                    control.addEventListener(
                        "change",
                        function () {
                            if (researchWorkspaceLoaded) {
                                loadInstructorDashboard();
                            }
                        }
                    );
                }
            });

        }
    );

})();