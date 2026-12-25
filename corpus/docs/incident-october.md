# Incident review: 19 October, double billing

## What happened

About 640 customers were charged twice for September.

## Cause

An operator restarted the invoice run after a slow night. The run had no guard against being started twice, and the Basalt primary was busy with an index rebuild at the time.

## Follow-up

Each invoice run now carries a unique run key and a second start is refused. Refunds were completed within four working days. Index rebuilds were moved to Saturday afternoon.
