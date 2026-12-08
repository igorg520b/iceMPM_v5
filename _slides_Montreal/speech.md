# Speech draft: Material Point Method for Modelling Sea Ice Breakup

Target: 20 minutes. Bracketed timings are per slide.

## Slide 1: Title

**[0:20]** Thank you. My name is Igor Gribanov, and this is joint work with Professor Takuji Waseda at the University of Tokyo. I will talk about the material point method, and about how we use it to model the breakup of landfast sea ice in Nares Strait.

## Slide 2: Nares Strait

**[0:40]** Nares Strait lies between Ellesmere Island and Greenland, and connects the Lincoln Sea to Baffin Bay. For most of the winter the ice in the strait does not move. It is landfast, held in place behind ice arches. In early summer this sheet breaks up, and the ice is flushed south. Our goal is to hindcast this breakup for 2024. In the satellite images the first cracks appear on June 8, and the sheet breaks up on June 10. The simulation starts four days earlier, on June 6, and covers twelve and a half days. The black box on the map is Kennedy Channel, where the breakup that I will show begins.

## Slide 3: June 2024

**[0:45]** These are three Sentinel-2 images of the strait in June 2024. On June 6 the ice is a single sheet, with no visible cracks. On June 10 the sheet fails: within a few hours, cracks run through Kennedy Channel and into Kane Basin. By June 18 the ice is a field of floes. So in twelve days, the same material goes from a solid plate to something that moves like a granular medium. This transition is what we want to model: when the ice breaks, where the cracks go, and how the broken ice moves afterwards.

## Slide 4: Franklin Island, June 13, 2025 (full-screen image)

**[0:50]** Before I explain the method, let us look at the ice itself. This is a Sentinel-2 image near Franklin Island in Kennedy Channel, on June 13, 2025. The frame is about twenty-seven kilometres across. Most of the area is solid floes, several kilometres in size. Between them, where the cracks formed, there are fragments that are about an order of magnitude smaller. And between those fragments there is material that we cannot resolve at all with ten-metre pixels.

## Slide 5: Segmented image (full-screen image)

**[0:45]** Here is the same image after segmentation. The red outlines are the floes. Blue is open water. Yellow is the area where ice is present, but no individual pieces can be resolved; it is below the pixel size. Physically, the yellow material is probably an aggregate of quite solid pieces, one to five metres in size. But a simulation at this scale cannot treat it as a solid. From the point of view of the model, it is a granular material. So we need two kinds of material, solid and granular, and we need a rule that turns the first into the second.

## Slide 6: Material Points

**[1:15]** This is the idea of the material point method. The ice is represented by points, and each point is a sample of the material. In our runs the grid cell is fifty metres, with five points per cell on average, so one point stands for about five hundred square metres of ice. A point is not a floe, and it is not a grain. It carries mass, velocity, thickness, its temperature history and its deformation. And it carries a state. The blue points are solid ice. This is practically a linear elastic material: the strains stay below one tenth of a percent, until the point fractures. The red points are granular material: it cannot carry tension, and it yields under shear and under pressure. Where there is open water, there are simply no points.

A floe is then just a connected group of solid points. Nobody defines its shape. When a crack forms, the points along it change their state from solid to granular. This change happens once, and it is permanent.

## Slide 7: MPM for Snow

**[0:30]** A short detour. The material point method is well known in computer graphics. It was used for the snow in the film Frozen. Snow is a good example: it deforms plastically, and it becomes stiffer as it is compressed, so it can behave like powder or like a solid. For sea ice we use a different constitutive law, but the method itself handles both kinds of behaviour, the solid and the granular.

## Slide 8: MPM Time Step

**[1:25]** How do the points move? One time step has three parts. First, points to grid. Look at one node, the large dot in the first panel. All points inside the square around it, shown in red, contribute to this node: they give it their mass, their momentum, and the force from their internal stress. This is done for every node.

Second, on the grid, we solve the momentum equation. Here we add the wind drag and the current drag, and we set the velocity to zero on land nodes. This part looks like an ordinary grid-based model.

Third, grid to points. Now look at one point, the red one in the third panel. It takes its new velocity from the nine nodes around it. The point moves, and its deformation is updated. From the deformation we compute the stress, and we check the point for fracture and for yield. Then the grid is reset, and the cycle repeats.

One thing is important. The points never interact with each other directly. There is no contact detection and there are no collisions between points. All interaction goes through the grid. So although the method uses particles, it is a continuum method, and it is not a discrete element method. It is closer to the finite element method: the grid plays the role of the mesh, but the information that elements would hold is carried by the points. Because the points carry all of their history, nothing is diffused by advection, and there is no mesh that can distort.

## Slide 9: Setup

**[0:50]** This is the setup. The initial ice extent comes from the Sentinel-2 image of June 6, 2024. Each pixel of the image becomes one grid cell. The cells are fifty metres, and there are 82 million points. The ice thickness, the currents and the tide come from the GLO12 ocean analysis, at one twelfth of a degree. The wind and the surface temperature come from CARRA, at two and a half kilometres. Melting is not modelled, so each point keeps the thickness it gets from GLO12 at the start. The temperature inside the ice comes from a separate thermal simulation, spun up from May 1, which I will describe shortly. Then the simulation runs for twelve and a half days, with fixed parameters and with no further observations. The red polygon is the Kennedy Channel region that I will use later for the diagnostics.

## Slide 10: Intact Ice

**[1:00]** Solid ice stays elastic as long as its stress is inside this envelope. The horizontal axis is pressure, and the vertical axis is the deviatoric, or shear, stress. The envelope has a tensile limit on the left, a shear limit at the top, and a compressive limit on the right. All three scale with the flexural strength of that particular point. So as the ice warms, the envelope shrinks. I will show in a few slides where this strength comes from.

Two factors, one for tension and one for shear, were calibrated so that the ice holds until June 10. Their ratio is consistent with the ranges reported by Timco and Weeks. And the tensile strength that we obtain, about sixty kilopascals, is close to what the size-effect law of Dempsey gives for a specimen of fifty metres. When the stress reaches the envelope, the point fractures.

## Slide 11: Fractured Ice

**[0:50]** A fractured point follows a different rule: a Drucker-Prager yield surface. The material carries no tension. Its shear resistance is proportional to pressure, like friction. And under high pressure it crushes, which is our representation of ridging. The curves show how the cohesion decreases as shear accumulates. A fresh crack still has some strength. After some sliding, the material becomes loose rubble. With these parameters the model produces discrete cracks, as we see in the satellite images, and not a wide zone of slush.

## Slide 12: Surface Temperature

**[0:50]** Now, where does the strength come from? It depends on the temperature inside the ice. The input is only the surface temperature from the CARRA reanalysis. The map shows it on June 6: the ice in Kane Basin is still cold, while the channels are already close to melting. Below the surface we have no data, so we reconstruct the temperature. Each ice column is treated separately, with one-dimensional heat conduction. The top follows the CARRA surface temperature, and the bottom stays at the temperature of the ocean. We do not solve this equation on a vertical grid. The profile is written as a straight line between the two boundary values, plus three sine modes, which carry the lag of the interior behind the surface. Each mode has an exact update over the three-hour forcing interval, so the cost is very small. For thin ice the lag disappears within a day. For thick ice it lasts for weeks.

## Slide 13: Temperature Profile

**[0:35]** This is the temperature inside the ice, for a column three metres thick, at four dates. The temperature profile comes from a one-dimensional heat conduction model, which we solve for every point. The bottom of the ice stays at the temperature of the ocean. On May 1 the surface is cold. By June 1 the surface has warmed, but the middle of the ice is still cold: the interior lags behind the surface by weeks. By June 10, the day of the breakup, most of the column is close to the melting point.

## Slide 14: Ice Strength

**[1:10]** I would like to stay on this point for a moment. There is a large body of experimental work on the strength of sea ice: flexural, tensile and shear strength, and how they depend on temperature, salinity, brine volume, grain size and specimen size. We use two of these relations. The first gives the brine volume from temperature and salinity, after Frankenstein and Garner. The second gives the flexural strength from the brine volume, after Timco and O'Brien. The plot combines the two and draws them against temperature. As the ice approaches the melting point, its strength drops several times. We evaluate this at eight levels in the ice and average over the depth, which gives one number for each material point.

We do not want to discard this knowledge. In our model, this curve is part of the fracture criterion. Each piece of ice has its own temperature, and so it has its own strength. I should be clear about one thing. The dependence on temperature comes from measurements. But laboratory specimens are small, so the absolute level of strength at the fifty-metre scale is set by the two calibrated factors that I mentioned earlier.

## Slide 15: Thermal Weakening

**[0:50]** The plot shows the result at one location, eighty degrees north and sixty-nine degrees west, for thin ice and for thick ice. From early May to the middle of June, the strength falls from about five hundred kilopascals to about one hundred. Thin ice follows the surface temperature within about a day. Thick ice lags behind by weeks. So at the same moment, different parts of the ice cover have different strength. The dashed line is the day of the observed breakup.

## Slide 16: Forcing

**[0:35]** This is the forcing on June 10. The wind is channelled by the terrain, and it reaches twenty to twenty-five metres per second. The current is dominated by the semidiurnal tide, so it reverses about every twelve hours. Please note that the ocean product is coarse compared with the width of the channel. I will return to this point at the end.

## Slide 17: June 8

**[0:40]** Now the results. The simulation is on the left and the satellite image is on the right. In the simulation, white is intact ice, grey is fractured ice, and black is water. June 8 is the first day when a crack is visible in the satellite image. It is near Franklin Island and Crozier Island. The simulation has fractured zones near the same islands. Apart from that, nothing moves. There is one difference: in the south, near Smith Sound, a piece breaks off too early in the simulation.

## Slide 18: June 10

**[0:45]** June 10, late in the evening. The sheet fails over a large area within a few hours, in the simulation and in the observation. There is a dense network of cracks through Kennedy Channel and into Kane Basin, and the ice begins to separate into floes. North of Kennedy Channel the ice stays intact in both images. I should say that the amount of motion after the breakup is a calibration result. Three parameters of the yield surface were chosen to match it.

## Slide 19: June 18

**[0:35]** June 18, the end of the run. The ice has been fragmented for eight days. Most of it stays in Kane Basin, where the tide moves it back and forth. Only some floes leave through Smith Sound. The overall pattern is similar in the two images. But the satellite shows much finer fragmentation than the model can resolve.

## Slide 20: Timing

**[1:10]** This is the main result. These are averages over the Kennedy Channel region. The top panel is the drag stress from the wind and from the ocean current. The middle panel is the mean strength of the ice. The bottom panel is the fraction of material that has fractured.

Before June 10 the forcing is already strong, for four days, and the ice does not move. The forcing on June 10 is strong, but it is not exceptional. What changes is the strength: it falls from 245 to 144 kilopascals. The red band is the transition. It takes less than five hours, and the fractured fraction goes from three to sixteen percent. So in the model, the date of the breakup is set by the slow thermal weakening of the ice, and not by one particular storm. After the breakup the current drag drops, because the ice now moves with the water.

## Slide 21: Sensitivity

**[0:45]** Two checks. The first is resolution. We repeated the run with 21 million, 5 million and 1 million points. With 21 and with 5 million points we get the same breakup with the same parameters. With 1 million points the main breakup does not occur, unless the parameters are changed. The second check: we removed the thermal model and used a constant strength. With the strength of June 6, the ice never breaks. With the strength of June 10, it breaks in the first hours of the run. A constant strength gives only these two outcomes. So the thermal history is needed to obtain the date.

## Slide 22: 2025 and 2026

**[0:50]** I would like to be open about what does not work yet. These are images from June 13 of 2025 and of 2026. In both years the ice fractured around this date. And in both cases there was no strong wind. What we do see is the ocean forcing, and a rise of the surface temperature at the time of the fracture. When we simulate these two years, fracture does not occur in the model: the forces are not enough to break the ice. In reality they obviously were enough. So something is missing, in the model or in its inputs. I mention this as an open question, and I would be glad to hear your ideas.

## Slide 23: Before rafting, May 25, 2026 (full-screen image)

**[0:25]** Here is one process that the model does not have. This is an area of the strait on May 25, 2026. The ice is consolidated, and nothing is moving.

## Slide 24: After rafting, May 29, 2026 (full-screen image)

**[0:35]** This is the same area four days later. The ice on the left has broken up and has been pushed against the ice on the right. In the middle of the frame the sheets have slid over each other: this is rafting. The area of the ice decreases and its thickness increases, and this happens out of the plane. Our model is two-dimensional. It can record that the surface density has increased, but it has no mechanics for rafting itself.

## Slide 25: Limitations

**[0:55]** So what is missing? Rafting and ridging, as we just saw: thickening appears only as a change of surface density. The granular phase is simple. It has no dilatancy and a single friction angle. Several talks at this meeting address exactly these questions, and I hope to learn from them. There is no healing: the ice can break, but it cannot refreeze, so the model cannot form a new arch. The ocean forcing is an eight-kilometre product in a narrow channel. And several parameters were calibrated on a single event.

## Slide 26: Conclusion

**[0:40]** To conclude. The material point method follows the ice from a solid sheet, through fracture, to drifting floes, in one framework. The measured strength of ice, and its dependence on temperature, is part of the fracture model. For June 2024, the model reproduces the date of the breakup and the pattern of the cracks, and the date is set by thermal weakening. The breakups of 2025 and 2026 are not reproduced yet, and processes such as rafting, dilatancy and healing are not represented. The code is available on GitHub.

## Slide 27: Thank you

**[0:10]** Thank you. I will be glad to take questions.

## Slide 28: Strength Field

**[backup]** The depth-averaged flexural strength at the start of the run and on the day of the breakup. The colour scale is the same in both panels. The ice is thicker in the north, so it warms more slowly and stays stronger.

## Slide 29: Stress Maps

**[backup]** Pressure and deviatoric stress at the start of the breakup. The intact, landfast part of the sheet carries the highest stress, with concentrations at the crack tips. Fragments that have already broken off are almost free of stress.

## Slide 30: Stress States

**[backup]** The distribution of pressure and deviatoric stress over all points at the start of the breakup, on a logarithmic colour scale. The red line is the fracture envelope and the dashed line is the yield surface, both drawn for the median strength. Each point has its own envelope.

## Slide 31: Ridging and Dispersal

**[backup]** The model is two-dimensional, but the ice is not area-preserving. The plastic part of the deformation records how the area covered by a point has changed. When it grows, the ice disperses and leads open. When it shrinks, the ice piles up into rubble, and the surface density increases.

## Slide 32: Appendix: Thermal Model

(no speech text)

## Slide 33: Appendix: Motion and Deformation

(no speech text)

## Slide 34: Appendix: Stress

(no speech text)

## Slide 35: Appendix: Fracture Envelope

(no speech text)

## Slide 36: Appendix: Yield Surface

(no speech text)

## Slide 37: Appendix: Admissible Stress

(no speech text)

## Slide 38: Appendix: Return Mapping

(no speech text)

## Slide 39: Appendix: Drag and Contact

(no speech text)

## Slide 40: Appendix: Parameters

(no speech text)

## Slide 41: Appendix: Strength Parameters

(no speech text)

## Slide 42: Appendix: Computation

(no speech text)
