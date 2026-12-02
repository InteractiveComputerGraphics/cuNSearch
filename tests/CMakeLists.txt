add_executable(cuNSearchTests
	main.cu
	${PROJECT_SOURCE_DIR}/demo/BruteForceCheck.h
)
target_include_directories(cuNSearchTests PRIVATE ${PROJECT_SOURCE_DIR}/demo)
target_link_libraries(cuNSearchTests PRIVATE cuNSearch)

add_test(NAME cuNSearchTests COMMAND cuNSearchTests)
