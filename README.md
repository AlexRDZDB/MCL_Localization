# Montecarlo Localization Problem

This project was done by Alejandro Rodriguez del Bosque for an assignment for class TE3003B at Tecnologico de Monterrey.

## Project Requirements

- A. Use a simple simulator like CoppeliaSim or Gazebo.
- B. Generate an environment layout (Map is already known).
- C. Decide grid dimensions (meters/pixel).
- D. Do a particle sample.
- E. Assign points to each particle based on particle sum values.
- F. Apply a particle filter.
- G. Estimate robot motion with Dead Reckoning.
- H. Move all best candidates in the direction of the robot.
- I. Repeat from step D.

## A. Use a simple simulator like CoppeliaSim or Gazebo
I am choosing to use CoppeliaSim do to the already integrated PioneerP3DX robot which will be used for this experiment. I will modify it to add a 2D LiDAR to the top. The readings from this LiDAR will be used for the localization.

## B. Generate an environment layout
Using CAD Software Onshape, I created small, house-like environment for the robot to traverse. From the sketch of this environment, I also asked Claude AI to generate a black and white occupany map with a pixel resolution of 5 cm². These are the results:
![CAD Sketch](images/EnvSketch.png)

The final environment that will be imported to CoppeliaSim is the following:
![Final Environment](images/PhysicalEnvironment.png)
![Environment in Coppleia](images/coppelia.png)

## C. Decide grid dimension
As previously stated, I chose a grid that represents 5 cm². The final image of the map looks the following way:
![Montecarlo Map](images/MonteCarloMap.png)
This map was created by Claude Sonnet 4.6 model.

## D. Particle Filter
For the particle filter, I first process the laser_scan topic and process it into an image I can read that resembles the map images previously shown. From there I overlap that image in multiple spots of the map image to obtain the best particles from there.