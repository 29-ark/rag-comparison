# Service: Frostwatch

Frostwatch collects temperature readings from trailers. Each sensor reports every 90 seconds over a mobile connection.

## Ownership and dependencies

Frostwatch is owned by the Compass Team. Readings are written to the Obsidian time series store. When a trailer drifts out of range, Frostwatch sends an alarm through Bellweather.

## Alarm rules

A frozen trailer raises an alarm when it stays above minus 15 degrees for ten minutes. A chilled trailer raises one above 7 degrees for twenty minutes. Door openings shorter than four minutes are ignored.
