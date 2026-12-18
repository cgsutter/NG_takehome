# Data Scientist Take-Home Exercise

## Background

You're joining as a data scientist supporting storm response for an electric and gas utility serving two territories, New York (NY) and New England (NE). When a storm approaches, the emergency planning and operations team decides how many external crews to request, if any. Today, those decisions rely on a vendor weather forecast, an internal outage model, and the judgment of a few experienced planners.

Kyle, the planning lead, wants to know whether better use of data can improve how the team requests crews and estimates outages.

We are not looking for a polished production model. We're looking for sound judgment.

---

## The data

Three CSV files are included. Field definitions are in `DATA_DICTIONARY.md`. All data is synthetic.

- `storms.csv`: one row per historical storm, with observed weather, outcomes, and crew counts
- `forecasts.csv`: forecasts for each storm from three weather vendors (A, B, C) at 24, 48 and 72 hours ahead
- `model_estimates.csv`: the current outage model's pre-storm predictions

As with most real-world data, you may find some quirks along the way. Part of the exercise is spotting them and deciding how to handle them.

---

## The problem statement

"When a storm is 48 hours out, we have to decide how many external crews to request. Right now that decision rests on our best judgment and experience."

---

## Deliverables

Prepare a **45-minute presentation** covering:

1. **Data audit.** What did you find in the data that affects how it can be used? What would you ask Kyle or the data owners?
2. **Crew demand.** Build a simple baseline that predicts how many external crews we'd need, using only information available 48 hours before a storm. How would you evaluate it, and how much would you trust it? Beyond data questions, what would you ask the emergency planning and operations team to better understand how these decisions are made today?

Please send the code behind your analysis as Python modules or scripts. It doesn't need to be production quality.

---

**AI tools** are permitted. Please submit a log of prompts used and be ready to discuss how you validated or adjusted the output.
