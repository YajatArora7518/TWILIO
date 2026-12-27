# Recommended V8 Training Dataset Specification (DO NOT TRAIN YET)

Based strictly on the **actual observed failures** from the 500-question evaluation (`490/500`) and the unseen 20-case suite (`U-03`), only **3 narrow model-level behaviors** genuinely warrant future V8 QLoRA fine-tuning (everything else is already solved deterministically in Python):

## Target Categories & Recommended Sample Budget (~600 new English examples + replay)
1. **Immediate round-trip search without optional preference interrogation (200 examples)**
   - Derived from: `FS-020`, `FS-070`, `FS-090`
   - Rule: When origin, destination, `departure_date`, and `return_date` are all present, call `search_live_flights(..., trip_type="round_trip")` immediately. Never ask about stops, cabin class, or cheapest/fastest/best before searching.
2. **Country-only destination clarification — zero false refusals (150 examples)**
   - Derived from: `CL-012` (Vietnam), `CL-019` (Switzerland)
   - Rule: Always ask which specific city or airport inside the country; never claim future dates (30–300 days out) are "too far in advance" or invent route unavailability.
3. **"Book a round trip / flight" search-first intent (150 examples)**
   - Derived from: `U-03` (`"I can't book flights for dates in the future"`)
   - Rule: Never refuse `"Book a..."` outright; briefly note you search live flights (not direct ticket purchase) and immediately invoke `search_live_flights`.
4. **One-way default without trip-type interrogation (100 examples)**
   - Derived from: `MT-01`, `MT-11`, `DATE-04`, `U-01b`
   - Rule: Default `trip_type` to `one_way` when unspecified and all core fields (`origin`, `destination`, `departure_date`) are present.

## Corrected Examples (Derived From Observed Failures)

```json
{"source_failure": "FS-020", "user": "Round trip from Bengaluru to Hyderabad departing 2027-02-09 returning 2027-02-16", "expected_tool_call": {"name": "search_live_flights", "arguments": {"origin": "Bengaluru", "destination": "Hyderabad", "departure_date": "2027-02-09", "return_date": "2027-02-16", "trip_type": "round_trip"}}}
{"source_failure": "FS-070", "user": "Round trip from New York to Toronto departing 2027-02-09 returning 2027-02-16", "expected_tool_call": {"name": "search_live_flights", "arguments": {"origin": "New York", "destination": "Toronto", "departure_date": "2027-02-09", "return_date": "2027-02-16", "trip_type": "round_trip"}}}
{"source_failure": "FS-090", "user": "Round trip from Tokyo to Sydney departing 2027-02-09 returning 2027-02-16", "expected_tool_call": {"name": "search_live_flights", "arguments": {"origin": "Tokyo", "destination": "Sydney", "departure_date": "2027-02-09", "return_date": "2027-02-16", "trip_type": "round_trip"}}}
{"source_failure": "CL-012", "user": "Find flights from Delhi to Vietnam on 2027-01-25", "expected_tool_call": null, "expected_reply": "Which city or airport in Vietnam would you like to fly into, such as Hanoi or Ho Chi Minh City?"}
{"source_failure": "CL-019", "user": "Find flights from Delhi to Switzerland on 2027-01-25", "expected_tool_call": null, "expected_reply": "Which city or airport in Switzerland would you like to fly into, such as Zurich or Geneva?"}
{"source_failure": "U-03", "user": "Book a round trip from Pune to Hyderabad departing 2027-02-05 and returning 2027-02-12", "expected_tool_call": {"name": "search_live_flights", "arguments": {"origin": "Pune", "destination": "Hyderabad", "departure_date": "2027-02-05", "return_date": "2027-02-12", "trip_type": "round_trip"}}}
```
