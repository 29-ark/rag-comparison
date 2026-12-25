# Platform: data stores and queues

The Lantern Team operates every shared data store.

## Basalt

Basalt is the main relational database. It runs as one primary with two replicas. Full copies are taken every night at 01:00 and kept for 35 days.

## Feldspar

Feldspar holds map and location data. It is rebuilt from public road data every Sunday.

## Obsidian

Obsidian keeps sensor readings. Raw readings are deleted after 14 months, while hourly averages are kept for seven years.

## Drumline

Drumline is the message queue. Messages that nobody reads are dropped after 72 hours. It runs on three machines in the Leith data hall.
