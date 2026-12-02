add_executable(Demo
    main.cu
    BruteForceCheck.h
)
add_dependencies(Demo cuNSearch)
target_link_libraries(Demo PRIVATE cuNSearch)

# The demo compares every search with a brute-force search and fails on mismatches.
add_test(NAME cuNSearchDemo COMMAND Demo)
