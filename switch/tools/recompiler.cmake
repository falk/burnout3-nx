# Override the pinned source explicitly with FETCHCONTENT_SOURCE_DIR_XBE_SDK.
include(FetchContent)
FetchContent_Declare(xbe_sdk GIT_REPOSITORY https://github.com/falk/XboxXBERecomp.git GIT_TAG caf8c1bef9d98409a40c61e28379bff5c80039f2)
FetchContent_MakeAvailable(xbe_sdk)
