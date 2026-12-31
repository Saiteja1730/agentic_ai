# Aurora Cloud Platform - Operations Handbook

Version 2.3. Owner: Platform Reliability. Last reviewed 12 March 2026.

## 1. Service tiers and availability

Aurora is sold in three tiers: Standard, Priority and Enterprise.

The monthly uptime commitment is 99.5 percent for Standard, 99.9 percent for Priority and 99.95 percent for Enterprise. Uptime is measured per calendar month across all regions a tenant uses. Service credits are issued only when the monthly figure falls below the committed number.

## 2. Incident escalation

A Sev1 incident is acknowledged by the on-call engineer within 5 minutes of the page. If the page has not been acknowledged after 15 minutes, the pager rotation escalates automatically to the on-call platform lead. A Sev2 incident is acknowledged within 60 minutes and escalates to the platform lead after 4 hours.

The escalation matrix and the current rotation live in Appendix B. The shared inbox for escalations is platform-oncall@aurora.example.

## 3. Rate limits

Standard tenants may send 600 requests per minute per tenant. Priority and Enterprise tenants may send 3,000 requests per minute per tenant. Short bursts of up to twice the per-minute limit are allowed for 30 seconds before the gateway starts returning 429 responses.

## 4. Latency budget

In the ap-south-1 region the p95 read latency budget is 250 milliseconds and the p95 write latency budget is 400 milliseconds. A release that pushes p95 above budget for two consecutive hours is rolled back automatically.

## 5. Maintenance windows

Planned maintenance runs on Sundays between 02:00 and 04:00 IST. Customers receive notice 7 days before a maintenance window, and no maintenance is scheduled during the last five days of a quarter.

## 6. Pricing

Standard is billed at 0.42 US dollars per 1,000 requests. Priority is billed at 0.31 US dollars per 1,000 requests when the tenant commits to an annual volume floor. Enterprise pricing is negotiated per contract.
