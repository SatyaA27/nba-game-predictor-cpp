CXX = g++
CXXFLAGS = -std=c++11 -O3 -Wall -Wextra
TARGET = nba_predictor
SOURCES = src/main.cpp src/predictor.cpp
HEADERS = src/predictor.h

all: $(TARGET)

$(TARGET): $(SOURCES) $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SOURCES)

clean:
	rm -f $(TARGET) $(TARGET).exe

run: $(TARGET)
	./$(TARGET)
