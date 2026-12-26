import os
import serpapi
from dotenv import load_dotenv

load_dotenv()

client = serpapi.Client(
    api_key=os.environ["SERPAPI_API_KEY"]
)

# Search live flights
results = client.search({
    "engine": "google_flights",
    "departure_id": "DEL",
    "arrival_id": "BKK",
    "currency": "INR",
    "hl": "en",
    "type": "2",
    "outbound_date": "2027-01-15",
    "stops": "1",
    "adults": "1"
})

# Check API errors
if results.get("error"):
    print("API Error:", results["error"])
    raise SystemExit(1)

# Combine all flight results
flights = (
    results.get("best_flights", [])
    + results.get("other_flights", [])
)

# Remove incomplete flight results
flights = [
    f for f in flights
    if isinstance(f.get("price"), (int, float))
    and f["price"] > 0
    and isinstance(f.get("total_duration"), (int, float))
    and f["total_duration"] > 0
    and f.get("flights")
]

print("Total valid flights found:", len(flights))

if not flights:
    print("No matching flights found.")
    raise SystemExit(0)


# Function to display flight details
def display_flight(flight):
    segments = flight["flights"]
    duration = flight["total_duration"]

    print("Price: INR", flight["price"])
    print("Duration:", duration // 60, "h", duration % 60, "m")
    print("Airline:", segments[0].get("airline"))
    print("Departure:", segments[0]["departure_airport"]["time"])
    print("Arrival:", segments[-1]["arrival_airport"]["time"])
    print("Stops:", len(segments) - 1)


# Display all available flights
for index, flight in enumerate(flights, start=1):
    print("\n" + "-" * 40)
    print("FLIGHT", index)
    display_flight(flight)


# Find cheapest flight
cheapest = min(flights, key=lambda f: f["price"])

# Find fastest flight
fastest = min(flights, key=lambda f: f["total_duration"])

# Calculate best overall flight
min_price = cheapest["price"]
min_duration = fastest["total_duration"]

best = min(
    flights,
    key=lambda f: (
        0.6 * (f["price"] / min_price)
        + 0.4 * (f["total_duration"] / min_duration)
    )
)

# Display final recommendations
for category, flight in [
    ("CHEAPEST FLIGHT", cheapest),
    ("FASTEST FLIGHT", fastest),
    ("BEST OVERALL FLIGHT", best)
]:
    print("\n" + "=" * 40)
    print(category)
    print("=" * 40)
    display_flight(flight)

print("\nFlight search completed successfully.")