#pragma once

// A hand landmark.
// x and y are normalized between 0 and 1.
// z is relative depth.
struct Landmark {
    float x;
    float y;
    float z;
};
