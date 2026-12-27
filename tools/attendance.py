from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from getpass import getpass
import re
import math


def get_attendance():

    # Get student credentials securely
    roll_number = input("Enter Registration Number: ")
    password = getpass("Enter Password: ")
    campus = input("Enter Campus (VIIT / VIEW / PHARMA): ").upper()

    if campus not in ["VIIT", "VIEW", "PHARMA"]:
        raise ValueError("Invalid campus selection")

    driver = webdriver.Chrome()
    wait = WebDriverWait(driver, 25)

    try:
        # Open attendance website
        driver.get("https://attendancetracker-six.vercel.app/")

        # Find login fields
        fields = wait.until(
            lambda d: [
                e for e in d.find_elements(By.TAG_NAME, "input")
                if e.is_displayed() and e.is_enabled()
            ]
        )

        fields[0].send_keys(roll_number)
        fields[1].send_keys(password)

        # Select campus
        campus_button = wait.until(
            EC.element_to_be_clickable((
                By.XPATH,
                f"//*[self::button or self::label]"
                f"[normalize-space()='{campus}']"
            ))
        )
        campus_button.click()

        # Submit login
        wait.until(
            EC.element_to_be_clickable((
                By.XPATH,
                "//button[normalize-space()='Submit']"
            ))
        ).click()

        # Wait for attendance dashboard
        wait.until(
            EC.visibility_of_element_located((
                By.XPATH,
                "//*[contains(.,'Present attendance')]"
            ))
        )

        # Read dashboard text
        page_text = driver.find_element(
            By.TAG_NAME, "body"
        ).text

        # Extract overall attendance
        percentage = float(re.search(
            r"Present attendance\s*([\d.]+)\s*%",
            page_text,
            re.I
        ).group(1))

        # Extract attended and held periods
        attended = int(re.search(
            r"Number of periods attended\s*(\d+)",
            page_text,
            re.I
        ).group(1))

        total = int(re.search(
            r"Number of periods held\s*(\d+)",
            page_text,
            re.I
        ).group(1))

        # Calculate required additional periods
        required = 0

        if percentage < 75:
            required = math.ceil(
                (0.75 * total - attended) / 0.25
            )

        return {
            "attendance": percentage,
            "attended_periods": attended,
            "total_periods": total,
            "target": 75,
            "periods_to_attend": required,
            "status": (
                "Low attendance" if percentage < 75
                else "On track"
            )
        }

    finally:
        driver.quit()


if __name__ == "__main__":
    result = get_attendance()
    print(result)