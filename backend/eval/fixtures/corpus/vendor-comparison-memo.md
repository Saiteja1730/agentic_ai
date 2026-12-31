# Vendor Comparison Memo - Cloud Platform Shortlist

Prepared for the procurement review. Three vendors were assessed on availability, rate limits, key rotation and price.

## Aurora Cloud Platform

Aurora offers a 99.95 percent monthly uptime commitment on its Enterprise tier and 99.5 percent on Standard. The rate limit is 600 requests per minute on Standard and 3,000 on the higher tiers. Customer-managed keys rotate every 90 days. Standard pricing is 0.42 US dollars per 1,000 requests. Aurora has a region in ap-south-1 with data residency in India.

## Nimbus Compute

Nimbus offers a 99.99 percent monthly uptime commitment on every tier, the highest of the three. There is no region in India, so workloads needing data residency in India cannot use Nimbus. The rate limit is 1,200 requests per minute per tenant. Keys rotate every 365 days and customer-managed keys are not supported. Pricing is 0.55 US dollars per 1,000 requests with no volume discount.

## Cirrus Stack

Cirrus offers a 99.9 percent monthly uptime commitment and a rate limit of 900 requests per minute per tenant. Customer-managed keys rotate every 180 days. Pricing is 0.50 US dollars per 1,000 requests, dropping to 0.35 above 50 million requests a month. Cirrus has a region in Mumbai.

## Recommendation

None. The memo records the facts above for the review meeting.
