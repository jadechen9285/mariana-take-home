# Weather and haulage: data exercise

## The question

The operations team wants to know **how weather affects haulage at the
mine**, so they can plan around it. Use the data here to find out what you
can and tell us what you'd recommend.

This is deliberately open-ended. There's no single right answer and no
required model. Some directions you could take, in any order (or none):

- Does weather change how much material gets moved? By how much?
- *How* does it act: do trucks stop, slow down, or both?
- Which weather measurements matter and which don't?
- How quickly do operations recover after a rain event?
- How confident are you in each finding, and what could be fooling you?
- What would you tell a planner, and what extra data would you ask for?

We care more about how you reason, the assumptions you make and how you
check them than about polish. Real operational data is messy. When you hit
something ambiguous, make a reasonable call, write it down and move on.

## Background

The data comes from a small open-pit mine. Material is dug in the pit by a
single **loader** (an excavator) and carried to a **dump** by two
**autonomous haul trucks** (`T1`, `T2`). Each truck carries about 100
tonnes. The trucks drive themselves on unpaved haul roads, and a human
supervisor monitors the fleet.

- **Day shift** (roughly 07:00–17:00) is the main production shift.
- **Night shift** hauling happens on some nights but not most.
- All times are local mine time. Dates have been shifted for anonymity, but
  days of the week are real.

## Key terms

**Haul cycle.** One round trip of a truck. It starts when the truck leaves
the dump empty and ends when it finishes its next dump. A cycle breaks into
phases:

| Phase | What happens |
| --- | --- |
| travel empty | Drive from the dump to the loader |
| queue at loader | Wait because the loader is busy with the other truck |
| spot at loader | Maneuver into position next to the loader |
| load | The loader fills the truck bed |
| travel loaded | Drive full from the loader to the dump |
| queue at dump | Wait for access to the dump area |
| spot at dump | Maneuver into position at the dump edge |
| dump | Tip the load out |

**Cycle time** is the total duration of a cycle. It's the standard
productivity measure: shorter cycles mean more loads per hour, and tonnes
moved ≈ number of cycles × payload.

**Haul leg.** One drive between the loader and the dump, in one direction:
`loaded` (loader → dump) or `empty` (dump → loader). A leg covers only the
driving part of a cycle and comes from the truck's GPS track, so it also
carries the path's distance and elevation change. The route changes over
time as the pit gets deeper and the dump moves.

**Baseline travel time.** For each leg, a physics model estimates how long
the drive should take given that exact path (distance, grade, speed limits,
truck performance) on a dry road with no traffic. It knows nothing about
weather. It's a model, not ground truth.

**Downtime.** The trucks log every period they're not actively hauling,
with a status and a reason:

- `OPS_DOWN`: the truck can run but is stopped for an operational reason
  (safety stops, system faults, site lockouts, shift change).
- `STANDBY`: the truck can run but isn't being used (no production
  scheduled, no supervisor available, breaks, parked).
- `MECH_DOWN`: being repaired or serviced.

Some abbreviations in the reasons: AHS = autonomous haulage system; EPB =
emergency park brake; AEB = automatic emergency braking; a "lead queue" or
"zone queue" is waiting behind another vehicle or for an area to clear.

**Evapotranspiration (ET).** The amount of water the weather can evaporate
in an hour, in mm. It's high on hot, sunny, windy, dry hours and near zero
at night. Think of it as drying potential.

## Files (`data/`)

| File | One row per | Rows |
| --- | --- | --- |
| `weather_hourly.csv` | hour | ~3.6k |
| `haul_cycles.csv` | completed haul cycle | ~12k |
| `haul_legs.csv` | haul leg | ~26k |
| `truck_downtime.csv` | downtime period of one truck | ~25k |

Time coverage isn't the same in every file.

### `weather_hourly.csv`

Average of three weather stations on site.

| Column | Meaning |
| --- | --- |
| `hour_start` | Start of the hour |
| `rain_mm` | Rain in that hour (mm) |
| `rain_rate_max_mm_per_h` | Peak rain intensity during the hour (mm/h) |
| `evapotranspiration_mm` | Drying potential in that hour (mm) |
| `temp_f` | Mean temperature (°F) |
| `humidity_pct` | Relative humidity at the end of the hour (%) |
| `solar_radiation_w_m2` | Mean solar radiation (W/m²) |
| `wind_avg_mph`, `wind_gust_mph` | Mean and peak wind speed (mph) |

### `haul_cycles.csv`

| Column | Meaning |
| --- | --- |
| `truck` | `T1` or `T2` |
| `cycle_end` | When the cycle's dump finished |
| `total_s` | Cycle time (seconds) |
| `travel_empty_s` … `dump_s` | Seconds in each phase (see the table above). Blank means the phase wasn't recorded. |
| `payload_t` | Tonnes carried, from the truck's scale |

### `haul_legs.csv`

| Column | Meaning |
| --- | --- |
| `truck` | `T1` or `T2` |
| `leg_start` | When the truck started driving |
| `direction` | `loaded` or `empty` |
| `travel_s` | Actual driving time (seconds) |
| `distance_m` | Path length (m) |
| `elevation_change_m` | End elevation minus start elevation (m) |
| `baseline_s` | Physics-model travel time for the same path on a dry road (seconds) |

### `truck_downtime.csv`

| Column | Meaning |
| --- | --- |
| `truck` | `T1` or `T2` |
| `status` | `OPS_DOWN`, `STANDBY` or `MECH_DOWN` |
| `reason` | Reason logged by the system or the supervisor |
| `start`, `end` | Start and end of the period |

Any time not covered by a downtime row is time the truck was active, or
wasn't logging at all.


## Quick Start

```bash
# 1. Install dependencies
uv sync

# 2. Generate all high-resolution figures into figures/
uv run python src/make_figures.py

# 3. Explore notebooks in order (01 -> 04)
uv run jupyter lab notebooks/