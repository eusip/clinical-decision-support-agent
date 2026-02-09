#!/usr/bin/env python3
"""Test all patients and save results to JSON."""

import json
import httpx
import time

API_BASE_URL = "http://localhost:8000"


def main():
    # Get patient list
    response = httpx.get(f"{API_BASE_URL}/assess/patients")
    patients = response.json()["patients"]

    results = []

    print("Testing all 10 patients...")
    for patient in patients:
        patient_id = patient["patient_id"]
        print(f"  Assessing {patient_id}...", end=" ")

        try:
            response = httpx.post(f"{API_BASE_URL}/assess/{patient_id}", timeout=60.0)
            data = response.json()

            result = {
                "patient_id": data["patient_id"],
                "risk_level": data["risk_level"],
                "reasoning": data["reasoning"],
                "output": data["output"],
                "confidence": data["confidence"]
            }
            results.append(result)
            print(f"{data['risk_level']}")

            # Small delay to avoid rate limiting
            time.sleep(0.5)

        except Exception as e:
            print(f"ERROR: {e}")
            results.append({
                "patient_id": patient_id,
                "error": str(e)
            })

    # Save to JSON file
    output_file = "/Users/ebenge/repos/clinical-decision-support-agent/data/patient_results.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {output_file}")
    print(f"\nSummary:")
    for r in results:
        if "error" not in r:
            print(f"  {r['patient_id']}: {r['risk_level']}")


if __name__ == "__main__":
    main()
