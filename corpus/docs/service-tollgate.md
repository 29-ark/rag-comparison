# Service: Tollgate

Tollgate produces invoices and records payments. It bills customers on the first working day of the month.

## Ownership and dependencies

Tollgate is owned by the Ledger Team. Invoices live in the Basalt database. Card payments pass through an outside processor named Pellworth. Tollgate sends reminders through Bellweather.

## Money rules

Invoices are due after 30 days. A late fee of 2 percent is added after 45 days. Credit notes above 5,000 euros need approval from Odile Marsh.
