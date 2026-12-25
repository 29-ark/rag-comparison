# Service: Wayfinder

Wayfinder plans truck routes. It takes confirmed bookings, driver hours and road closures and produces a route sheet for every vehicle at 03:30 each night.

## Ownership and dependencies

Wayfinder is owned by the Compass Team. It reads booking changes from the Drumline queue and keeps its road map in the Feldspar database. It asks Frostwatch for the temperature class of each trailer.

## Behaviour under stress

If the nightly plan takes longer than 45 minutes, Wayfinder stops optimising and issues the best plan found so far. Dispatchers see an amber banner when this happens.
