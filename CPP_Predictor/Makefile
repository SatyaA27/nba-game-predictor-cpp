CXX = g++
CXXFLAGS = -std=c++11 -O3 -Wall
TARGET = nba_predictor

all: $(TARGET)

$(TARGET): main.cpp predictor.cpp predictor.h
	$(CXX) $(CXXFLAGS) -o $(TARGET) main.cpp predictor.cpp

clean:
	rm -f $(TARGET) $(TARGET).exe

run: $(TARGET)
	./$(TARGET)