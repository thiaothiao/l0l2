set(CMAKE_INCLUDE_CURRENT_DIR ON)

add_executable(linear main.cpp)
target_link_libraries(linear PRIVATE l0l2::headers)

add_custom_command(TARGET linear POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE_DIR:linear>/$<TARGET_FILE_NAME:linear>
            ${CMAKE_CURRENT_BINARY_DIR}/$<TARGET_FILE_NAME:linear>
)

set_target_properties(linear PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON)

