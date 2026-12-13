# Override the pinned source explicitly with FETCHCONTENT_SOURCE_DIR_XBE_SDK.
include(FetchContent)
FetchContent_Declare(xbe_sdk GIT_REPOSITORY https://github.com/falk/XboxXBERecomp.git GIT_TAG 81fde31312bae480acc03190f3f17cdcdb7538dd)
FetchContent_MakeAvailable(xbe_sdk)
