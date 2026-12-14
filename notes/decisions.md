# Design decisions

Each entry: date, decision, options considered, reason, who decided.
Decide before looking at test-split results.

## Open
- [ ] Host definition (srcip only?)
- [ ] Split rule: 70/10/20 by flow count or by time; handling of the two capture days
- [ ] Feature exclusions beyond IPs/ports/timestamps/labels (TTL features?)
- [ ] Label: binary `Label` for training, `attack_cat` for analysis only?
- [ ] Context window k (choose on validation only)
- [ ] Number of OOF blocks m

## Decided
