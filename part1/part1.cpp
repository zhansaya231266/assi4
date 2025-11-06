#include <iostream>
#include <vector>
#include <cmath>
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

int G_TessellationN = 10;

glm::vec3 G_ControlPoints[4][4] = {
    // V=0
    { { -1.0f, 0.0f, -1.0f }, { -0.5f, 0.5f, -1.0f }, { 0.5f, 0.5f, -1.0f }, { 1.0f, 0.0f, -1.0f } },
    // V=1
    { { -1.0f, 0.5f, -0.5f }, { -0.5f, 1.0f, -0.5f }, { 0.5f, 1.0f, -0.5f }, { 1.0f, 0.5f, -0.5f } },
    // V=2
    { { -1.0f, 0.5f, 0.5f },  { -0.5f, 1.0f, 0.5f },  { 0.5f, 1.0f, 0.5f },  { 1.0f, 0.5f, 0.5f } },
    // V=3
    { { -1.0f, 0.0f, 1.0f },  { -0.5f, 0.5f, 1.0f },  { 0.5f, 0.5f, 1.0f },  { 1.0f, 0.0f, 1.0f } }
};

// index of selected control point
int G_SelectedPointIndex = 0;

unsigned int G_PatchVAO, G_ControlPointsVAO;
unsigned int G_PatchVBO, G_ControlPointsVBO;
unsigned int G_ShaderID;
unsigned int G_AxesVAO;

// patch data
std::vector<float> G_PatchData;
std::vector<float> G_ControlPointsData;

// camera parameters
glm::vec3 G_CameraPos = glm::vec3(4.0f, 3.0f, 5.0f);
glm::vec3 G_CameraTarget = glm::vec3(0.0f, 0.5f, 0.0f);
float G_CameraRadius = 6.0f;
float G_CameraAngleX = glm::radians(-30.0f);
float G_CameraAngleY = glm::radians(45.0f);
float G_CameraSpeed = 0.05f;
float G_Sensitivity = 0.01f;
double G_LastX, G_LastY;
bool G_FirstMouse = true;

// shader sources
const char* G_VertexShaderSource = R"glsl(
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aColor;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;
uniform bool isControlPoint;
uniform vec3 selectedColor;

out vec3 finalColor;

void main()
{
    gl_Position = projection * view * model * vec4(aPos, 1.0);

    if (isControlPoint) {
        finalColor = aColor;
        gl_PointSize = 10.0;
    } else {
        finalColor = aColor;
    }
}
)glsl";

const char* G_FragmentShaderSource = R"glsl(
#version 330 core
in vec3 finalColor;
out vec4 FragColor;

void main()
{
    FragColor = vec4(finalColor, 1.0);
}
)glsl";


// cubic Bernstein polynomial B_k,3(t)
float BernsteinPolynomial(int k, float t) {
    switch (k) {
    case 0: return (1.0f - t) * (1.0f - t) * (1.0f - t);
    case 1: return 3.0f * t * (1.0f - t) * (1.0f - t);
    case 2: return 3.0f * t * t * (1.0f - t);
    case 3: return t * t * t;
    default: return 0.0f;
    }
}

// iterative calculation of point on Bezier patch
glm::vec3 CalculatePatchPoint(float u, float v) {
    glm::vec3 point(0.0f);
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            float bu = BernsteinPolynomial(i, u);
            float bv = BernsteinPolynomial(j, v);
            point += bu * bv * G_ControlPoints[j][i];
        }
    }
    return point;
}

// calculation of partial derivative dS/du
glm::vec3 CalculatePartialDerivativeU(float u, float v) {
    glm::vec3 du(0.0f);
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            float bu_prime = 0.0f;

            if (i == 0) bu_prime = -3.0f * (1.0f - u) * (1.0f - u);
            else if (i == 1) bu_prime = 3.0f * (1.0f - u) * (1.0f - u) - 6.0f * u * (1.0f - u);
            else if (i == 2) bu_prime = 6.0f * u * (1.0f - u) - 3.0f * u * u;
            else if (i == 3) bu_prime = 3.0f * u * u;

            float bv = BernsteinPolynomial(j, v);
            du += bu_prime * bv * G_ControlPoints[j][i];
        }
    }
    return du;
}

// calculation of partial derivative dS/dv
glm::vec3 CalculatePartialDerivativeV(float u, float v) {
    glm::vec3 dv(0.0f);
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            float bu = BernsteinPolynomial(i, u);
            float bv_prime = 0.0f;

            if (j == 0) bv_prime = -3.0f * (1.0f - v) * (1.0f - v);
            else if (j == 1) bv_prime = 3.0f * (1.0f - v) * (1.0f - v) - 6.0f * v * (1.0f - v);
            else if (j == 2) bv_prime = 6.0f * v * (1.0f - v) - 3.0f * v * v;
            else if (j == 3) bv_prime = 3.0f * v * v;

            dv += bu * bv_prime * G_ControlPoints[j][i];
        }
    }
    return dv;
}


// calculation of normal vector at (u,v)
glm::vec3 CalculatePatchNormal(float u, float v) {
    glm::vec3 du = CalculatePartialDerivativeU(u, v);
    glm::vec3 dv = CalculatePartialDerivativeV(u, v);
    return glm::normalize(glm::cross(du, dv));
}


// generates patch vertex and color data with flat shading
void GeneratePatch() {
    G_PatchData.clear();

    float step = 1.0f / G_TessellationN;

    // material and light properties
    const glm::vec3 patchDiffuseColor(0.2f, 0.7f, 0.2f);
    const glm::vec3 ambientColor(0.1f, 0.1f, 0.1f);
    const glm::vec3 lightColor(1.0f, 1.0f, 1.0f);

    //  calculate all patch vertices
    std::vector<std::vector<glm::vec3>> vertices(G_TessellationN + 1, std::vector<glm::vec3>(G_TessellationN + 1));
    for (int i = 0; i <= G_TessellationN; ++i) {
        float u = i * step;
        for (int j = 0; j <= G_TessellationN; ++j) {
            float v = j * step;
            vertices[i][j] = CalculatePatchPoint(u, v);
        }
    }

    for (int i = 0; i < G_TessellationN; ++i) {
        for (int j = 0; j < G_TessellationN; ++j) {
            glm::vec3 v0 = vertices[i][j];
            glm::vec3 v1 = vertices[i + 1][j];
            glm::vec3 v2 = vertices[i][j + 1];
            glm::vec3 v3 = vertices[i + 1][j + 1];

            glm::vec3 normal1 = glm::normalize(glm::cross(v1 - v0, v2 - v0));
            glm::vec3 center1 = (v0 + v1 + v2) / 3.0f;
            glm::vec3 finalColor1 = ambientColor;

            glm::vec3 L = glm::normalize(G_CameraPos - center1);

            float diff = glm::max(0.0f, glm::dot(normal1, L));
            finalColor1 += patchDiffuseColor * lightColor * diff;

            for (glm::vec3 v : { v0, v1, v2 }) {
                G_PatchData.push_back(v.x); G_PatchData.push_back(v.y); G_PatchData.push_back(v.z);
                G_PatchData.push_back(finalColor1.x); G_PatchData.push_back(finalColor1.y); G_PatchData.push_back(finalColor1.z);
            }

            glm::vec3 normal2 = glm::normalize(glm::cross(v3 - v1, v2 - v1));
            glm::vec3 center2 = (v1 + v3 + v2) / 3.0f;
            glm::vec3 finalColor2 = ambientColor;
            L = glm::normalize(G_CameraPos - center2);
            float diff2 = glm::max(0.0f, glm::dot(normal2, L));
            finalColor2 += patchDiffuseColor * lightColor * diff2;

            for (glm::vec3 v : { v1, v3, v2 }) {
                G_PatchData.push_back(v.x); G_PatchData.push_back(v.y); G_PatchData.push_back(v.z);
                G_PatchData.push_back(finalColor2.x); G_PatchData.push_back(finalColor2.y); G_PatchData.push_back(finalColor2.z);
            }
        }
    }

    glBindBuffer(GL_ARRAY_BUFFER, G_PatchVBO);
    glBufferData(GL_ARRAY_BUFFER, G_PatchData.size() * sizeof(float), G_PatchData.data(), GL_DYNAMIC_DRAW);
}

// generates control points vertex and color data
void GenerateControlPoints() {
    G_ControlPointsData.clear();
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            glm::vec3 p = G_ControlPoints[j][i];
            glm::vec3 color = (j * 4 + i == G_SelectedPointIndex) ? glm::vec3(1.0f, 0.0f, 0.0f) : glm::vec3(1.0f, 1.0f, 0.0f);

            G_ControlPointsData.push_back(p.x); G_ControlPointsData.push_back(p.y); G_ControlPointsData.push_back(p.z);
            G_ControlPointsData.push_back(color.x); G_ControlPointsData.push_back(color.y); G_ControlPointsData.push_back(color.z);
        }
    }

    glBindBuffer(GL_ARRAY_BUFFER, G_ControlPointsVBO);
    glBufferData(GL_ARRAY_BUFFER, G_ControlPointsData.size() * sizeof(float), G_ControlPointsData.data(), GL_DYNAMIC_DRAW);
}

// compiles shaders and links them into a program
unsigned int CompileShader(const char* vertexSource, const char* fragmentSource) {
    int success;
    char infoLog[512];

    unsigned int vertex = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(vertex, 1, &vertexSource, NULL);
    glCompileShader(vertex);
    glGetShaderiv(vertex, GL_COMPILE_STATUS, &success);
    if (!success) {
        glGetShaderInfoLog(vertex, 512, NULL, infoLog);
        std::cerr << "ERROR::SHADER::VERTEX::COMPILATION_FAILED\n" << infoLog << std::endl;
    }

    unsigned int fragment = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(fragment, 1, &fragmentSource, NULL);
    glCompileShader(fragment);
    glGetShaderiv(fragment, GL_COMPILE_STATUS, &success);
    if (!success) {
        glGetShaderInfoLog(fragment, 512, NULL, infoLog);
        std::cerr << "ERROR::SHADER::FRAGMENT::COMPILATION_FAILED\n" << infoLog << std::endl;
    }

    unsigned int shaderProgram = glCreateProgram();
    glAttachShader(shaderProgram, vertex);
    glAttachShader(shaderProgram, fragment);
    glLinkProgram(shaderProgram);
    glGetProgramiv(shaderProgram, GL_LINK_STATUS, &success);
    if (!success) {
        glGetProgramInfoLog(shaderProgram, 512, NULL, infoLog);
        std::cerr << "ERROR::SHADER::PROGRAM::LINKING_FAILED\n" << infoLog << std::endl;
    }

    glDeleteShader(vertex);
    glDeleteShader(fragment);

    return shaderProgram;
}

// sets up OpenGL objects (VAOs, VBOs, shaders)
void SetupOpenGLObjects() {
    G_ShaderID = CompileShader(G_VertexShaderSource, G_FragmentShaderSource);

    glGenVertexArrays(1, &G_PatchVAO);
    glGenBuffers(1, &G_PatchVBO);
    glBindVertexArray(G_PatchVAO);
    glBindBuffer(GL_ARRAY_BUFFER, G_PatchVBO);

    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);

    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);
    glBindVertexArray(0);

    glGenVertexArrays(1, &G_ControlPointsVAO);
    glGenBuffers(1, &G_ControlPointsVBO);
    glBindVertexArray(G_ControlPointsVAO);
    glBindBuffer(GL_ARRAY_BUFFER, G_ControlPointsVBO);

    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);

    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);
    glBindVertexArray(0);

    glGenVertexArrays(1, &G_AxesVAO);
    unsigned int axesVBO;
    glGenBuffers(1, &axesVBO);
    float axes[] = {
        0.0f, 0.0f, 0.0f,  1.0f, 0.0f, 0.0f, // X-axis (Red)
        2.0f, 0.0f, 0.0f,  1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f,  0.0f, 1.0f, 0.0f, // Y-axis (Green)
        0.0f, 2.0f, 0.0f,  0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f,  0.0f, 0.0f, 1.0f, // Z-axis (Blue)
        0.0f, 0.0f, 2.0f,  0.0f, 0.0f, 1.0f
    };
    glBindVertexArray(G_AxesVAO);
    glBindBuffer(GL_ARRAY_BUFFER, axesVBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(axes), axes, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);
    glBindVertexArray(0);
    glDeleteBuffers(1, &axesVBO);
}

// updates camera position based on spherical coordinates
void UpdateCamera() {
    G_CameraPos.x = G_CameraTarget.x + G_CameraRadius * cos(G_CameraAngleY) * cos(G_CameraAngleX);
    G_CameraPos.y = G_CameraTarget.y + G_CameraRadius * sin(G_CameraAngleX);
    G_CameraPos.z = G_CameraTarget.z + G_CameraRadius * sin(G_CameraAngleY) * cos(G_CameraAngleX);
}


// processing keyboard input
void KeyCallback(GLFWwindow* window, int key, int scancode, int action, int mods) {
    if (action != GLFW_PRESS) return;

    // camera reset (R)
    if (key == GLFW_KEY_R) {
        G_CameraRadius = 6.0f;
        G_CameraAngleX = glm::radians(-30.0f);
        G_CameraAngleY = glm::radians(45.0f);
        UpdateCamera();
        GeneratePatch();
        return;
    }

    // change tessellation resolution (+= increase, -= decrease)
    if (key == GLFW_KEY_EQUAL || key == GLFW_KEY_KP_ADD) {
        G_TessellationN = glm::min(G_TessellationN + 1, 60);
        std::cout << "Resolution N: " << G_TessellationN << std::endl;
        GeneratePatch();
        return;
    }
    if (key == GLFW_KEY_MINUS || key == GLFW_KEY_KP_SUBTRACT) {
        G_TessellationN = glm::max(G_TessellationN - 1, 5);
        std::cout << "Resolution N: " << G_TessellationN << std::endl;
        GeneratePatch();
        return;
    }

    // select control point (0-9, Q, W, E, A, S, D)
    int newIndex = -1;
    if (key >= GLFW_KEY_0 && key <= GLFW_KEY_9) newIndex = key - GLFW_KEY_0;
    else if (key == GLFW_KEY_Q) newIndex = 10;
    else if (key == GLFW_KEY_W) newIndex = 11;
    else if (key == GLFW_KEY_E) newIndex = 12;
    else if (key == GLFW_KEY_A) newIndex = 13;
    else if (key == GLFW_KEY_S) newIndex = 14;
    else if (key == GLFW_KEY_D) newIndex = 15;

    if (newIndex >= 0 && newIndex <= 15) {
        G_SelectedPointIndex = newIndex;
        std::cout << "Selected Control Point: P_" << G_SelectedPointIndex / 4 << "," << G_SelectedPointIndex % 4 << std::endl;
        GenerateControlPoints();
        return;
    }

    // control point movement (WASDZX)
    glm::vec3* p = &G_ControlPoints[G_SelectedPointIndex / 4][G_SelectedPointIndex % 4];
    bool pointMoved = false;

    if (key == GLFW_KEY_D) { p->x += G_CameraSpeed; pointMoved = true; } // +X
    else if (key == GLFW_KEY_A) { p->x -= G_CameraSpeed; pointMoved = true; } // -X
    else if (key == GLFW_KEY_W) { p->y += G_CameraSpeed; pointMoved = true; } // +Y
    else if (key == GLFW_KEY_S) { p->y -= G_CameraSpeed; pointMoved = true; } // -Y
    else if (key == GLFW_KEY_Z) { p->z += G_CameraSpeed; pointMoved = true; } // +Z
    else if (key == GLFW_KEY_X) { p->z -= G_CameraSpeed; pointMoved = true; } // -Z

    if (pointMoved) {
        GeneratePatch();
        GenerateControlPoints();
    }
}

// input processing for mouse movement (camera rotation)
void MouseCallback(GLFWwindow* window, double xpos, double ypos) {
    if (G_FirstMouse) {
        G_LastX = xpos;
        G_LastY = ypos;
        G_FirstMouse = false;
    }

    // camera rotation when left mouse button is pressed
    if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS) {
        float xoffset = (float)(xpos - G_LastX);
        float yoffset = (float)(G_LastY - ypos);

        G_CameraAngleY += xoffset * G_Sensitivity;
        G_CameraAngleX += yoffset * G_Sensitivity;

        G_CameraAngleX = glm::clamp(G_CameraAngleX, glm::radians(-89.0f), glm::radians(89.0f));

        UpdateCamera();
        GeneratePatch();
    }

    G_LastX = xpos;
    G_LastY = ypos;
}

// process mouse scroll input (camera zoom)
void ScrollCallback(GLFWwindow* window, double xoffset, double yoffset) {
    G_CameraRadius -= (float)yoffset;
    G_CameraRadius = glm::clamp(G_CameraRadius, 1.0f, 20.0f);
    UpdateCamera();
    GeneratePatch();
}


int main() {
    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW" << std::endl;
        return -1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window = glfwCreateWindow(1280, 720, "Part 1", NULL, NULL);
    if (window == NULL) {
        std::cerr << "Failed to create GLFW window" << std::endl;
        glfwTerminate();
        return -1;
    }
    glfwMakeContextCurrent(window);

    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        std::cerr << "Failed to initialize GLAD" << std::endl;
        return -1;
    }


    glViewport(0, 0, 1280, 720);
    glEnable(GL_DEPTH_TEST);

    glEnable(GL_PROGRAM_POINT_SIZE);

    glfwSetKeyCallback(window, KeyCallback);
    glfwSetCursorPosCallback(window, MouseCallback);
    glfwSetScrollCallback(window, ScrollCallback);

    SetupOpenGLObjects();

    UpdateCamera();
    GeneratePatch();
    GenerateControlPoints();

    std::cout << "Controls: 0-9, QWEASD points  | Z/X point movement | -/= resolution N | R reset\n";

    // 5. render loop
    while (!glfwWindowShouldClose(window)) {
        glClearColor(0.1f, 0.1f, 0.1f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        glUseProgram(G_ShaderID);

        // matrix
        glm::mat4 projection = glm::perspective(glm::radians(45.0f), 1280.0f / 720.0f, 0.1f, 100.0f);
        glm::mat4 view = glm::lookAt(G_CameraPos, G_CameraTarget, glm::vec3(0.0f, 1.0f, 0.0f));
        glm::mat4 model = glm::mat4(1.0f);

        glUniformMatrix4fv(glGetUniformLocation(G_ShaderID, "projection"), 1, GL_FALSE, glm::value_ptr(projection));
        glUniformMatrix4fv(glGetUniformLocation(G_ShaderID, "view"), 1, GL_FALSE, glm::value_ptr(view));
        glUniformMatrix4fv(glGetUniformLocation(G_ShaderID, "model"), 1, GL_FALSE, glm::value_ptr(model));

        glUniform1i(glGetUniformLocation(G_ShaderID, "isControlPoint"), 0);
        glBindVertexArray(G_PatchVAO);
        glDrawArrays(GL_TRIANGLES, 0, G_PatchData.size() / 6);
        glBindVertexArray(0);

        glUniform1i(glGetUniformLocation(G_ShaderID, "isControlPoint"), 0);
        glBindVertexArray(G_AxesVAO);
        glDrawArrays(GL_LINES, 0, 6);
        glBindVertexArray(0);

        glUniform1i(glGetUniformLocation(G_ShaderID, "isControlPoint"), 1);
        glBindVertexArray(G_ControlPointsVAO);
        glDrawArrays(GL_POINTS, 0, G_ControlPointsData.size() / 6);
        glBindVertexArray(0);

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    glDeleteVertexArrays(1, &G_PatchVAO);
    glDeleteBuffers(1, &G_PatchVBO);
    glDeleteProgram(G_ShaderID);
    glfwTerminate();
    return 0;
}