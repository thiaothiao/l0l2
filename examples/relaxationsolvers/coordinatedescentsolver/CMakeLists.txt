set(CMAKE_INCLUDE_CURRENT_DIR ON)

add_executable(coordinatedescent main.cpp)
target_link_libraries(coordinatedescent PRIVATE l0l2::headers)

add_custom_command(TARGET coordinatedescent POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE_DIR:coordinatedescent>/$<TARGET_FILE_NAME:coordinatedescent>
            ${CMAKE_CURRENT_BINARY_DIR}/$<TARGET_FILE_NAME:coordinatedescent>
)

set_target_properties(coordinatedescent PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON)

