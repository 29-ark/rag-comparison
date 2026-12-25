# Service: Quayside

Quayside is the booking service. Customers use it to reserve space on a truck and to change or cancel a reservation.

## Ownership and dependencies

Quayside is owned by the Harbour Team. It stores reservations in the Basalt database and publishes an event to the Drumline queue whenever a booking changes. It calls Tollgate to check whether a customer has unpaid invoices.

## Limits

A single booking may contain at most 40 pallets. Larger consignments have to be split by the customer. The public endpoint accepts 120 requests per minute from each account and answers with status 429 above that.
