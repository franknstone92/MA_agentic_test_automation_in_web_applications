from abc import ABC, abstractmethod
from typing import Sequence, Tuple

import asyncio
import subprocess


class EvaluationSystem(ABC):
    """
    Defines a system that can be evaluated by the agent framework.
    """

    def __init__(self, *, name: str, base_url: str):
        self.name = name
        self.base_url = base_url

    @abstractmethod
    async def reset(self) -> None:
        """
        Reset the system to a clean state before a task is executed.
        """
        pass

    @abstractmethod
    async def get_tasks(self) -> Sequence[Tuple[str , bool]]:
        """
        Returns the list of tasks for this system.
        """
        pass

class PetClinic(EvaluationSystem):
    """
    Evaluation setup for the Demo Shop web application.
    """

    CONTAINER_NAME = "petclinic-app-standalone"
    STARTUP_DELAY_SECONDS = 20

    def __init__(self):
        super().__init__(
            name="PetClinic",
            base_url="http://localhost:8080/",
        )

    async def reset(self) -> None:
        """
        Restart the Docker container to reset application state.
        """
        subprocess.run(
            ["docker", "restart", self.CONTAINER_NAME],
            check=True,
        )

        # Give the app time to boot
        print(f"Wait for {self.STARTUP_DELAY_SECONDS} seconds to reset system.")
        await asyncio.sleep(self.STARTUP_DELAY_SECONDS)
        print("Done waiting.")

    # ----------------
    # Tasks
    # ----------------

    async def get_tasks(self) -> Sequence[Tuple[str , bool]]:
        """
        Return evaluation tasks for the demo shop.
        """
        # SIMPLE

        s1 = ("""
        Given this is the current URL: "http://localhost:8080/owners/find"
        When I search for an owner with the last name "Franklin"
        Then "George Franklin" can be seen as an owner
        """, False)
        
        s2 = ("""
        Given this is the current URL: "http://localhost:8080/owners/new"
        When I add a person with first name "John" and last name "Smith" as a new pet owner
        Then "John Smith" is an owner
        """, True)

        s3 = ("""
        Given this is the current URL: "http://localhost:8080/owners/2/pets/new"
        When I add "Jamie" as a "cat" born on "2023-05-12" as a new pet for the existing owner "Betty Davis"
        Then "Betty Davis" has a cat named "Jamie"
        """, True)

        s4 = ("""
        Given this is the current URL: "http://localhost:8080/owners/4/edit"
        When I change the "address" of "Harold Davis" to "123 Main Street" and the "city" to "Springfield"
        Then the new "address" of "Harold Davis" is "123 Main Street" in the new city "Springfield"
        """, True)

        s5 = ("""
        Given this is the current URL: "http://localhost:8080/owners/6/edit"
        When I change the "telephone number" of "Jean Coleman" to "6095556643"
        Then the new "telephone number" of "Jean Coleman" is "6095556643"
        """, True)

        s6 = ("""
        Given this is the current URL: "http://localhost:8080/owners/7/pets/9/edit"
        When I change the pet type of "Jeff Black"s existing pet "Lucky" to "cat"
        Then the pet named "Lucky" is a "cat"
        """, True)

        s7 = ("""
        Given this is the current URL: "http://localhost:8080/vets.html"
        When I search for the speciality of the veterinarian "Helen Leary"
        Then I find the speciality "radiology" for "Helen Leary"
        """, False)

        s8 = ("""
        Given this is the current URL: "http://localhost:8080/vets.html"
        When I check the specialities of the veterinarians for a "dentist"
        Then I find the veterinarian "Linda Douglas" with speciality containing "dentist"
        """, False)
        
        s9 = ("""
        Given this is the current URL: "http://localhost:8080/owners/3/pets/3/visits/new"
        When I add a visit for the pet "Rosy" of the existing owner "Eduardo Rodriquez" on "23rd May 2024" about "paw injury"
        Then the pet "Rosy" has an appointment about "paw injury" on "23rd May 2024"
        """, True)

        # COMPLEX
        
        c10 = ("""
        Given this is the current URL: "http://localhost:8080/owners/new"
        When I add a person with first name "Tom" and last name "Smith" as a new pet owner with address "412 Main Street" with city "Springfield" and phone number "6095916230"

        Given the owner "Tom Smith" exists and this owner page is open
        When I edit the owner and change the "city" to "New York City"

        Given the owner "Tom Smith" exists and this owner page is open
        When I add "Sam" as a "cat" born on "2023-05-03" as a new pet for "Tom Smith"

        Given the owner "Tom Smith" exists and this owner page is open
        When I add "Mike" as a "snake" born on "2023-04-01" as a new pet for "Tom Smith"

        Given the owner "Tom Smith" exists and this owner page is open and this owner has a cat named "Sam"
        When I add a visit for "Tom Smith"'s pet "Sam" the cat about "paw injury" on "22nd August 2024"

        Given the owner "Tom Smith" exists and this owner page is open and this owner has a snake named "Mike"
        When I edit the pet and change the pet type of "Tom Smith"'s pet "Mike" to "hamster"

        Given the owner "Tom Smith" exists and this owner page is open and this owner has a hamster named "Mike"
        When I add a visit for "Tom Smith"'s pet "Mike" the hamster about "teeth problems" on "28th July 2024"
        Then all the inserted data can be found in the application
        """, True)

        c11 = ("""
        Given this is the current URL: "http://localhost:8080/"
        When I navigate to the "Find Owners" section

        Given the "Find Owners" section page is open
        When I search for an owner with last name "Cooper"
        Then the application tells me that none such owner exists

        Given the "Find Owners" section page is open
        When I navigate to the "Add Owners" section

        Given the "Add Owners" section page is open
        When I add a person with first name "Angelina" and last name "Cooper" as a new pet owner with address "357 Second Street" with city "Chicago" and phone number "6095366426"

        Given the "Find Owners" section page is not open
        When I navigate to the "Find Owners" section

        Given the "Find Owners" section page is open
        When I search for an owner with last name "Cooper"
        Then the application shows the owner "Angelina Cooper" to me
        """, True)

        c12 = ("""
        Given this is the current URL: "http://localhost:8080/"
        When I navigate to the overview of the veterinarians

        Given the first page with an overview of the veterinarians is open
        When I search for every veterinarian with speciality "none" on every veterinarian page
        Then I find 2 veterinarians

        Given the current page is any page of the veterinarians overview
        When I navigate to the first page of the overview of the veterinarians

        Given the first page with an overview of the veterinarians is open
        When I search for every veterinarian with speciality "radiology" on every veterinarian page
        Then I find 2 veterinarians
        """, False)

        # NEGATIVE

        n13 = ("""
        Given this is the current url: "http://localhost:8080/owners/find"
        When I click on the "Filter" button next to the search bar
        Then I see five options to filter owners
        """, False)

        n14 = ("""
        Given this is the current url: "http://localhost:8080/owners/1/pets/new"
        When I add "Simba" as a "lion" born on "2023-05-12" as a new pet for the existing owner "George Franklin"
        Then "George Franklin" has a lion named "Simba"
        """, True)

        n15 = ("""
        Given this is the current URL: "http://localhost:8080/owners/new"
        When I add a person with first name "Jackie" and last name "Chan" as a new pet owner with address "345 Jack Street" with city "Springfield" and phone number "7266/61936"
        Then "Jackie Chan" is added as an owner
        """, True)

        return [
            s1,s2,s3,s4,s5,
            s6,s7,s8,s9,
            c10,c11,c12,
            n13,n14,
            n15
        ]
    



class JuiceShop(EvaluationSystem):
    """
    Evaluation setup for the Demo Shop web application.
    """

    CONTAINER_NAME = "juice-shop"
    STARTUP_DELAY_SECONDS = 30

    def __init__(self):
        super().__init__(
            name="JuiceShop",
            base_url="http://localhost:3000/",
        )

    async def reset(self) -> None:
        """
        Restart the Docker container to reset application state.
        """
        subprocess.run(
            ["docker", "restart", self.CONTAINER_NAME],
            check=True,
        )

        # Give the app time to boot
        print(f"Wait for {self.STARTUP_DELAY_SECONDS} seconds to reset system.")
        await asyncio.sleep(self.STARTUP_DELAY_SECONDS)
        print("Done waiting.")

    # ----------------
    # Tasks
    # ----------------

    async def get_tasks(self) -> Sequence[Tuple[str , bool]]:
        """
        Return evaluation tasks for the demo shop.
        """
        # SIMPLE

        s1 = ("""
        Given I am on http://localhost:3000/
        When I search for 'Apple Juice'
        Then I should see search results containing 'Apple Juice'
        """, False)
        
        s2 = ("""
        Given I am on http://localhost:3000/
        When I search for 'Quince Juice'
        Then I should see search results containing 'Quince Juice'
        """, False)

        return [
            s1,s2
        ]
    

class BugZilla(EvaluationSystem):
    """
    Evaluation setup for the Demo Shop web application.
    """

    CONTAINER_NAME = "bugzilla"
    COMPOSE_FILE = r"G:\Projects\bugzilla\docker-compose.yml"
    STARTUP_DELAY_SECONDS = 30

    def __init__(self):
        super().__init__(
            name="BugZilla",
            base_url="http://127.0.0.1:8080",
        )

    async def reset(self) -> None:
        """
        Restart the Docker container to reset application state.
        """
        # subprocess.run(
        #     ["docker", "compose", "-p", self.PROJECT_NAME, "restart"],
        #     check=True,
        # )
        # Stop and remove containers (keeps images)
        subprocess.run(["docker", "compose", "-f", self.COMPOSE_FILE, "down"], check=True)
        # Recreate from existing images (no rebuild)
        subprocess.run(["docker", "compose", "-f", self.COMPOSE_FILE, "up", "-d", "--no-build"], check=True)

        # Give the app time to boot
        print(f"Wait for {self.STARTUP_DELAY_SECONDS} seconds to reset system.")
        await asyncio.sleep(self.STARTUP_DELAY_SECONDS)
        print("Done waiting.")

    # ----------------
    # Tasks
    # ----------------

    async def get_tasks(self) -> Sequence[Tuple[str , bool]]:
        """
        Return evaluation tasks for the demo shop.
        """

        s1 = ("""
        Given this is the current url: "http://127.0.0.1:8080"
        When I login with Email Address "admin@bugzilla.test" and password "password01!"
        Then I am logged in to the system
        """, False)

        s2 = ("""
        Given this is the current url: "http://127.0.0.1:8080"
        And I login with Email Address "admin@bugzilla.test" and password "password01!"
        And I navigate to url: "http://127.0.0.1:8080/enter_bug.cgi?product=TestProduct"
        And I enter "Test" as summary and generate some text in the Decription
        And I select Severity "critical"
        When I click "Submit Bug"
        Then the bug is submitted and I see it as "Open"
        """, False)

        s3 = ("""
        Given this is the current url: "http://127.0.0.1:8080/home"
        When I search for "Test" in the top search bar
        Then I see a list of reported bugs
        """, False)

        s4 = ("""
        Given this is the current url: "http://127.0.0.1:8080/describecomponents.cgi"
        When I search for "TestProduct" and press enter
        When I click on "TestComponent"
        Then I see a list of reported bugs
        """, False)

        s5 = ("""
        Given this is the current url: "http://127.0.0.1:8080/query.cgi?format=advanced"
        And under products I select "TestProduct" and under components I select "TestComponent"
        When I click "Search"
        Then I see a list of reported bugs
        """, False)

        s6 = ("""
        Given this is the current url: "http://127.0.0.1:8080/query.cgi?format=specific"
        When I select product "TestProduct" and I search for "Test"
        Then I see a list of reported bugs
        """, False)

        s7 = ("""
        Given this is the current url: "http://127.0.0.1:8080/login"
        And I login with Email Address "admin@bugzilla.test" and password "password01!"
        And I navigate to url: "http://127.0.0.1:8080/buglist.cgi?quicksearch=Test"
        And I click on an open Bug summary in the list
        When I change the status to "RESOLVED" and click "Save Changes"
        Then the bug is "Closed"
        """, False)


        return [
            s1, s2, s3, s4, s5 #, s6, s7
        ]