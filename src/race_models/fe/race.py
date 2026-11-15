from race_models.fe.config import RaceConfig
from race_models.fe.engine.simulator import simulate_race


def main() -> None:
    race = RaceConfig()

    result = simulate_race(
        race_config=race,
        seed=42
    )

    cars_by_number = {car.car_number: car for car in result.cars}

    print("Race finished!")

    top_three = [
        f"{position}. {cars_by_number[car_number].driver}"
        for position, car_number in enumerate(result.final_order[:3], start=1)
    ]
    print("Result: " + " | ".join(top_three))


if __name__ == "__main__":
    main()
