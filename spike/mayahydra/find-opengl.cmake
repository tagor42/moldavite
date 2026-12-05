# Included after project(maya-hydra) (CMAKE_PROJECT_maya-hydra_INCLUDE, build-mayahydra.zsh).
# MayaUSD's pxrConfig.cmake lists OpenGL::GL in garch's link interface but never finds OpenGL;
# Autodesk's own USD install does. Find it before MayaHydra's find_package(USD).
find_package(OpenGL REQUIRED)
