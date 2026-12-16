# Results

`reported_metrics.csv` transcribes the aggregate numbers in the CS541 report; it is not a freshly computed result. The report additionally states detector recall 91.83% (2,204/2,400), false-positive rate 2.79% (67/2,400), and mean generated-token costs on an equal faithful/conflicting mixture of approximately 1,602 (selective), 876 (Strong EF), and 1,551 (discard).

The source ZIP excluded historical outputs. Use `scripts/export_course_data.py` to recover the exact course-only structured predictions and token counts, then `scripts/analyze.py` to calculate the metrics independently. No raw generated traces should be published.
