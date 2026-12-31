# Aurora Cloud Platform - Security Addendum

Version 1.1. Owner: Security Engineering. Applies to all tiers unless a clause names a tier.

## 1. Encryption

All tenant data is encrypted at rest with AES-256 and in transit with TLS 1.3. Encryption is on by default and cannot be turned off for any tier.

## 2. Key management and rotation

Tenants on the Enterprise tier may bring customer-managed keys. Customer-managed keys must rotate every 90 days. Automatic rotation may be disabled only with a written exception approved by the security board, and the exception expires after 12 months.

Platform-managed keys rotate every 180 days.

## 3. Breach notification

Aurora notifies affected tenants of a confirmed data breach within 72 hours of confirmation. The notification names the affected data classes, the regions involved and the remediation steps taken.

## 4. Audit log retention

Enterprise tenants keep audit logs for 400 days. Standard tenants keep audit logs for 90 days. Priority tenants keep audit logs for 180 days. Logs are immutable once written and are exported daily to the tenant's storage bucket.

## 5. Privileged access

Break-glass accounts require two approvers from the security board. A break-glass session expires after 4 hours and is recorded in the audit log with the approving identities.

## 6. Data residency

Data written to ap-south-1 stays in India. Backups of ap-south-1 are stored in ap-south-2. Cross-region restore is available only for Enterprise tenants.
