from glob import glob

from setuptools import setup

PACKAGE = "fr3_ball_place"
setup(
    name=PACKAGE,
    version="0.1.0",
    packages=[PACKAGE],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{PACKAGE}"]),
        (f"share/{PACKAGE}", ["package.xml"]),
        (f"share/{PACKAGE}/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="FR3 demo: find the yellow ball and the grey support with the RealSense, put the ball on the support.",
    license="Apache-2.0",
    entry_points={"console_scripts": [
        f"detector = {PACKAGE}.detector:main",
        f"sequencer = {PACKAGE}.sequencer:main",
        f"record = {PACKAGE}.record:main",
        f"replay = {PACKAGE}.replay:main",
        f"ballctl = {PACKAGE}.ballctl:main",
    ]},
)
